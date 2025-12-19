import re
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

from app.core.config import settings
from app.core.logger import logger

class TopicClassifier:
    """
    Classify questions into topics using keyword matching and ML
    """
    
    def __init__(self, subject: str = None):
        self.subject = subject
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Load topic mappings
        self.topic_keywords = self._load_topic_keywords()
        
        # Initialize vectorizer for ML-based classification
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Topic models (will be trained)
        self.topic_models = {}
        self.is_trained = False
    
    def _load_topic_keywords(self) -> Dict[str, Dict[str, List[str]]]:
        """Load topic keywords from configuration"""
        # Default topic keywords for common subjects
        default_topics = {
            "DAA": {
                "Divide and Conquer": ["divide", "conquer", "merge sort", "quick sort", "binary search", "strassen"],
                "Greedy Algorithms": ["greedy", "optimal", "minimum", "maximum", "knapsack", "activity selection"],
                "Dynamic Programming": ["dynamic", "memoization", "overlapping", "subproblems", "optimal substructure"],
                "Backtracking": ["backtrack", "n-queens", "graph coloring", "hamiltonian", "subset sum"],
                "Branch and Bound": ["branch", "bound", "0/1 knapsack", "traveling salesman", "least cost"],
                "NP-Completeness": ["np", "complete", "hard", "reduction", "p vs np", "satisfiability"],
                "Sorting Algorithms": ["sort", "bubble", "insertion", "selection", "heap", "radix"],
                "Graph Algorithms": ["graph", "bfs", "dfs", "dijkstra", "prim", "kruskal", "shortest path"],
            },
            "OS": {
                "Process Management": ["process", "thread", "scheduling", "context switch", "pcb"],
                "Memory Management": ["memory", "paging", "segmentation", "virtual", "page fault"],
                "File Systems": ["file", "directory", "inode", "fat", "ntfs", "ext"],
                "Deadlocks": ["deadlock", "prevention", "avoidance", "detection", "recovery"],
                "Synchronization": ["semaphore", "mutex", "monitor", "critical section", "race condition"],
                "I/O Management": ["i/o", "device", "driver", "interrupt", "dma"],
            },
            "DBMS": {
                "Relational Model": ["relation", "table", "tuple", "attribute", "key", "integrity"],
                "SQL": ["sql", "select", "join", "group by", "having", "subquery"],
                "Normalization": ["normalization", "1nf", "2nf", "3nf", "bcnf", "functional dependency"],
                "Transactions": ["transaction", "acid", "serializability", "concurrency", "lock"],
                "Indexing": ["index", "b-tree", "hash", "clustered", "non-clustered"],
                "Query Processing": ["query", "optimization", "execution plan", "cost estimation"],
            }
        }
        
        # Try to load from file if exists
        topics_file = settings.METADATA_DIR / "topics" / f"{self.subject.lower()}_topics.json"
        if topics_file.exists():
            try:
                with open(topics_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load topics file: {e}")
        
        # Return default topics for the subject
        if self.subject and self.subject in default_topics:
            return {self.subject: default_topics[self.subject]}
        
        return default_topics
    
    def classify_question(self, question_text: str, subject: str = None) -> Tuple[str, float]:
        """
        Classify a question into a topic
        
        Returns:
            Tuple of (topic_name, confidence_score)
        """
        if subject is None:
            subject = self.subject
        
        if subject not in self.topic_keywords:
            return "Unknown", 0.0
        
        # Preprocess text
        processed_text = self._preprocess_text(question_text)
        
        # Method 1: Keyword-based classification
        keyword_topic, keyword_score = self._classify_by_keywords(
            processed_text, 
            subject
        )
        
        # Method 2: ML-based classification (if trained)
        ml_topic, ml_score = self._classify_by_ml(processed_text, subject)
        
        # Combine results
        if ml_score > keyword_score:
            return ml_topic, ml_score
        else:
            return keyword_topic, keyword_score
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for classification"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', ' ', text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                lemma = self.lemmatizer.lemmatize(token)
                processed_tokens.append(lemma)
        
        return ' '.join(processed_tokens)
    
    def _classify_by_keywords(self, text: str, subject: str) -> Tuple[str, float]:
        """Classify using keyword matching"""
        if subject not in self.topic_keywords:
            return "Unknown", 0.0
        
        topics = self.topic_keywords[subject]
        best_topic = "Unknown"
        best_score = 0.0
        
        for topic_name, keywords in topics.items():
            score = self._calculate_keyword_score(text, keywords)
            
            if score > best_score:
                best_score = score
                best_topic = topic_name
        
        # Normalize score
        normalized_score = min(best_score / 10, 1.0)
        
        return best_topic, normalized_score
    
    def _calculate_keyword_score(self, text: str, keywords: List[str]) -> float:
        """Calculate keyword matching score"""
        score = 0.0
        
        for keyword in keywords:
            # Check for exact match
            if keyword.lower() in text.lower():
                score += 3.0
            
            # Check for word-level match
            keyword_words = keyword.split()
            if len(keyword_words) > 1:
                # Multi-word keyword
                if all(word in text for word in keyword_words):
                    score += 5.0
        
        return score
    
    def _classify_by_ml(self, text: str, subject: str) -> Tuple[str, float]:
        """Classify using ML model"""
        if not self.is_trained or subject not in self.topic_models:
            return "Unknown", 0.0
        
        try:
            # Vectorize text
            text_vector = self.vectorizer.transform([text])
            
            # Get similarity scores with topic centroids
            similarities = {}
            for topic_name, centroid in self.topic_models[subject].items():
                similarity = cosine_similarity(text_vector, centroid.reshape(1, -1))[0][0]
                similarities[topic_name] = similarity
            
            # Get best matching topic
            if similarities:
                best_topic = max(similarities, key=similarities.get)
                best_score = similarities[best_topic]
                
                return best_topic, float(best_score)
            
        except Exception as e:
            logger.error(f"ML classification failed: {e}")
        
        return "Unknown", 0.0
    
    def train_models(self, training_data: List[Dict[str, Any]]):
        """
        Train ML models for topic classification
        
        Args:
            training_data: List of dicts with 'text' and 'topic' keys
        """
        try:
            # Group by subject
            subject_data = {}
            for item in training_data:
                subject = item.get('subject', 'unknown')
                if subject not in subject_data:
                    subject_data[subject] = []
                subject_data[subject].append(item)
            
            # Train for each subject
            for subject, data in subject_data.items():
                if len(data) < 10:  # Need minimum data
                    continue
                
                # Prepare texts and labels
                texts = [self._preprocess_text(item['text']) for item in data]
                topics = [item['topic'] for item in data]
                
                # Fit vectorizer
                self.vectorizer.fit(texts)
                
                # Vectorize texts
                vectors = self.vectorizer.transform(texts)
                
                # Calculate centroids for each topic
                topic_vectors = {}
                for topic in set(topics):
                    topic_indices = [i for i, t in enumerate(topics) if t == topic]
                    if topic_indices:
                        topic_vectors[topic] = vectors[topic_indices].mean(axis=0)
                
                # Store models
                if subject not in self.topic_models:
                    self.topic_models[subject] = {}
                
                self.topic_models[subject] = topic_vectors
            
            self.is_trained = True
            logger.info(f"Trained topic models for {len(subject_data)} subjects")
            
        except Exception as e:
            logger.error(f"Failed to train topic models: {e}")
    
    def extract_keywords(self, text: str, num_keywords: int = 10) -> List[str]:
        """Extract important keywords from text"""
        # Preprocess text
        processed_text = self._preprocess_text(text)
        
        # Split into words
        words = processed_text.split()
        
        # Count frequencies
        word_counts = Counter(words)
        
        # Get most common words
        keywords = [word for word, count in word_counts.most_common(num_keywords)]
        
        return keywords
    
    def classify_batch(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Classify multiple questions"""
        classified_questions = []
        
        for question in questions:
            text = question.get('text', '') or question.get('clean_text', '')
            subject = question.get('subject') or self.subject
            
            if not text:
                continue
            
            # Classify topic
            topic, confidence = self.classify_question(text, subject)
            
            # Extract keywords
            keywords = self.extract_keywords(text)
            
            # Update question with classification
            classified_question = {
                **question,
                'topic': topic,
                'topic_confidence': confidence,
                'keywords': keywords
            }
            
            classified_questions.append(classified_question)
        
        return classified_questions
    
    def save_models(self, output_dir: Path):
        """Save trained models to disk"""
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save vectorizer
            import joblib
            vectorizer_path = output_dir / "vectorizer.pkl"
            joblib.dump(self.vectorizer, vectorizer_path)
            
            # Save topic models
            models_path = output_dir / "topic_models.json"
            with open(models_path, 'w', encoding='utf-8') as f:
                # Convert numpy arrays to lists for JSON serialization
                serializable_models = {}
                for subject, topics in self.topic_models.items():
                    serializable_models[subject] = {}
                    for topic, vector in topics.items():
                        serializable_models[subject][topic] = vector.tolist()
                
                json.dump(serializable_models, f, indent=2)
            
            logger.info(f"Saved models to {output_dir}")
            
        except Exception as e:
            logger.error(f"Failed to save models: {e}")
    
    def load_models(self, input_dir: Path):
        """Load trained models from disk"""
        try:
            # Load vectorizer
            import joblib
            vectorizer_path = input_dir / "vectorizer.pkl"
            if vectorizer_path.exists():
                self.vectorizer = joblib.load(vectorizer_path)
            
            # Load topic models
            models_path = input_dir / "topic_models.json"
            if models_path.exists():
                with open(models_path, 'r', encoding='utf-8') as f:
                    models_data = json.load(f)
                
                # Convert lists back to numpy arrays
                for subject, topics in models_data.items():
                    self.topic_models[subject] = {}
                    for topic, vector_list in topics.items():
                        self.topic_models[subject][topic] = np.array(vector_list)
                
                self.is_trained = True
                logger.info(f"Loaded models from {input_dir}")
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}")