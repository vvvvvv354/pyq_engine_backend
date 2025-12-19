import re
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

from app.core.config import settings
from app.core.logger import logger

class DifficultyClassifier:
    """
    Classify question difficulty (Easy/Medium/Hard)
    """
    
    def __init__(self, use_ml: bool = True):
        self.use_ml = use_ml
        
        # Rule-based keywords
        self.difficulty_keywords = {
            'easy': [
                'define', 'state', 'list', 'name', 'what is', 'what are',
                'identify', 'mention', 'write', 'give', 'simple', 'basic',
                'explain briefly', 'short note', 'difference between',
                'advantages', 'disadvantages'
            ],
            'medium': [
                'explain', 'describe', 'discuss', 'compare', 'contrast',
                'illustrate', 'interpret', 'summarize', 'analyze', 'evaluate',
                'calculate', 'derive', 'prove', 'show', 'demonstrate',
                'application', 'example', 'implementation'
            ],
            'hard': [
                'design', 'develop', 'create', 'construct', 'formulate',
                'synthesize', 'justify', 'critique', 'investigate', 'research',
                'theorem', 'lemma', 'corollary', 'algorithm', 'optimize',
                'complex', 'advanced', 'novel', 'innovative'
            ]
        }
        
        # ML model
        self.ml_model = None
        self.vectorizer = None
        self.feature_names = []
        
        # Load trained model if exists
        if self.use_ml:
            self._load_pretrained_model()
    
    def classify(self, question_text: str, marks: Optional[int] = None) -> Tuple[str, float]:
        """
        Classify question difficulty
        
        Returns:
            Tuple of (difficulty_level, confidence_score)
        """
        # Clean text
        clean_text = self._clean_text(question_text)
        
        # Method 1: ML-based classification
        if self.use_ml and self.ml_model is not None:
            ml_difficulty, ml_confidence = self._classify_by_ml(clean_text)
        else:
            ml_difficulty, ml_confidence = None, 0.0
        
        # Method 2: Rule-based classification
        rule_difficulty, rule_confidence = self._classify_by_rules(clean_text, marks)
        
        # Combine results
        if ml_difficulty and ml_confidence > rule_confidence:
            return ml_difficulty, ml_confidence
        else:
            return rule_difficulty, rule_confidence
    
    def _clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def _classify_by_rules(self, text: str, marks: Optional[int]) -> Tuple[str, float]:
        """Classify using rule-based approach"""
        # Calculate keyword scores
        scores = {'easy': 0, 'medium': 0, 'hard': 0}
        
        for difficulty, keywords in self.difficulty_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    scores[difficulty] += 1
        
        # Consider marks
        if marks is not None:
            if marks <= 2:
                scores['easy'] += 2
            elif 3 <= marks <= 5:
                scores['medium'] += 2
            else:  # marks > 5
                scores['hard'] += 2
        
        # Consider text length (approximate word count)
        word_count = len(text.split())
        if word_count < 20:
            scores['easy'] += 1
        elif 20 <= word_count <= 50:
            scores['medium'] += 1
        else:  # word_count > 50
            scores['hard'] += 1
        
        # Determine difficulty
        if scores['hard'] > scores['medium'] and scores['hard'] > scores['easy']:
            difficulty = 'hard'
            confidence = scores['hard'] / sum(scores.values())
        elif scores['medium'] > scores['easy']:
            difficulty = 'medium'
            confidence = scores['medium'] / sum(scores.values())
        else:
            difficulty = 'easy'
            confidence = scores['easy'] / sum(scores.values())
        
        # Adjust confidence based on dominance
        max_score = max(scores.values())
        total_score = sum(scores.values())
        
        if total_score > 0:
            confidence = max_score / total_score
        
        return difficulty, confidence
    
    def _classify_by_ml(self, text: str) -> Tuple[Optional[str], float]:
        """Classify using ML model"""
        if self.ml_model is None or self.vectorizer is None:
            return None, 0.0
        
        try:
            # Vectorize text
            text_vector = self.vectorizer.transform([text])
            
            # Predict
            prediction = self.ml_model.predict(text_vector)[0]
            probabilities = self.ml_model.predict_proba(text_vector)[0]
            
            # Get confidence
            confidence = max(probabilities)
            
            return prediction, confidence
            
        except Exception as e:
            logger.error(f"ML classification failed: {e}")
            return None, 0.0
    
    def train_model(self, training_data: List[Dict[str, Any]]):
        """
        Train ML model for difficulty classification
        
        Args:
            training_data: List of dicts with 'text' and 'difficulty' keys
        """
        try:
            # Prepare data
            texts = []
            labels = []
            
            for item in training_data:
                text = item.get('text', '') or item.get('clean_text', '')
                difficulty = item.get('difficulty')
                
                if text and difficulty:
                    texts.append(self._clean_text(text))
                    labels.append(difficulty)
            
            if len(texts) < 20:  # Need minimum data
                logger.warning("Insufficient training data for ML model")
                return
            
            # Create vectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=500,
                stop_words='english',
                ngram_range=(1, 2)
            )
            
            # Vectorize texts
            X = self.vectorizer.fit_transform(texts)
            self.feature_names = self.vectorizer.get_feature_names_out()
            
            # Train model
            self.ml_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
            self.ml_model.fit(X, labels)
            
            logger.info(f"Trained difficulty classifier on {len(texts)} samples")
            
            # Save model
            self._save_model()
            
        except Exception as e:
            logger.error(f"Failed to train difficulty model: {e}")
    
    def _save_model(self):
        """Save trained model to disk"""
        try:
            models_dir = settings.MODELS_DIR / "difficulty"
            models_dir.mkdir(parents=True, exist_ok=True)
            
            # Save model
            model_path = models_dir / "classifier.pkl"
            joblib.dump(self.ml_model, model_path)
            
            # Save vectorizer
            vectorizer_path = models_dir / "vectorizer.pkl"
            joblib.dump(self.vectorizer, vectorizer_path)
            
            # Save feature names
            features_path = models_dir / "features.json"
            import json
            with open(features_path, 'w', encoding='utf-8') as f:
                json.dump(self.feature_names.tolist(), f)
            
            logger.info(f"Saved difficulty model to {models_dir}")
            
        except Exception as e:
            logger.error(f"Failed to save difficulty model: {e}")
    
    def _load_pretrained_model(self):
        """Load pretrained model from disk"""
        try:
            models_dir = settings.MODELS_DIR / "difficulty"
            
            model_path = models_dir / "classifier.pkl"
            vectorizer_path = models_dir / "vectorizer.pkl"
            
            if model_path.exists() and vectorizer_path.exists():
                self.ml_model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                
                # Load feature names
                features_path = models_dir / "features.json"
                if features_path.exists():
                    import json
                    with open(features_path, 'r', encoding='utf-8') as f:
                        self.feature_names = json.load(f)
                
                logger.info("Loaded pretrained difficulty model")
                
        except Exception as e:
            logger.warning(f"Could not load pretrained difficulty model: {e}")
    
    def extract_features(self, question_text: str, marks: Optional[int]) -> Dict[str, Any]:
        """Extract features for difficulty classification"""
        clean_text = self._clean_text(question_text)
        
        features = {
            'word_count': len(clean_text.split()),
            'sentence_count': len(re.split(r'[.!?]', question_text)),
            'avg_word_length': 0,
            'contains_diagram': bool(re.search(r'diagram|figure|image|chart', question_text, re.IGNORECASE)),
            'contains_table': bool(re.search(r'table|tabular', question_text, re.IGNORECASE)),
            'contains_code': bool(re.search(r'code|algorithm|pseudo|program', question_text, re.IGNORECASE)),
            'contains_math': bool(re.search(r'equation|formula|calculate|derive|prove', question_text, re.IGNORECASE)),
        }
        
        # Calculate average word length
        words = clean_text.split()
        if words:
            features['avg_word_length'] = sum(len(word) for word in words) / len(words)
        
        # Add marks feature
        if marks:
            features['marks'] = marks
        
        # Keyword counts
        for difficulty, keywords in self.difficulty_keywords.items():
            count = sum(1 for keyword in keywords if keyword in clean_text)
            features[f'{difficulty}_keyword_count'] = count
        
        return features
    
    def batch_classify(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Classify difficulty for multiple questions"""
        classified_questions = []
        
        for question in questions:
            text = question.get('text', '') or question.get('clean_text', '')
            marks = question.get('marks')
            
            if not text:
                continue
            
            # Classify difficulty
            difficulty, confidence = self.classify(text, marks)
            
            # Extract features
            features = self.extract_features(text, marks)
            
            # Update question
            classified_question = {
                **question,
                'difficulty': difficulty,
                'difficulty_confidence': confidence,
                'difficulty_features': features
            }
            
            classified_questions.append(classified_question)
        
        return classified_questions