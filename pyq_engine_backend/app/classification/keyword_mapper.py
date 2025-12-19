"""
Keyword mapper for subject and topic classification
Maps keywords to subjects and topics for intelligent question classification
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict
import numpy as np

from app.core.config import settings
from app.core.logger import logger

class KeywordMapper:
    """
    Maps keywords to subjects and topics for classification
    """
    
    def __init__(self):
        self.subject_keywords = self._load_subject_keywords()
        self.topic_keywords = self._load_topic_keywords()
        self.synonyms = self._load_synonyms()
        self.stop_words = self._load_stop_words()
        
    def _load_subject_keywords(self) -> Dict[str, List[str]]:
        """Load subject keywords from configuration"""
        # Generate keywords from subject names and topics
        subject_keywords = defaultdict(list)
        for subject, topics in settings.SUBJECTS_AND_TOPICS.items():
            # Add variations of the subject name
            subject_lower = subject.lower()
            subject_keywords[subject].append(subject_lower)
            subject_keywords[subject].extend(re.findall(r'\b\w+\b', subject_lower))
            
            # Add main topic words as subject keywords
            for topic in topics:
                subject_keywords[subject].extend(topic.lower().split())

        # Make keywords unique
        for subject in subject_keywords:
            subject_keywords[subject] = list(set(kw for kw in subject_keywords[subject] if len(kw) > 2))

        return subject_keywords
    
    def _load_topic_keywords(self) -> Dict[str, Dict[str, List[str]]]:
        """Load topic keywords for each subject"""
        # Generate topic keywords from the centralized settings
        topic_keywords = defaultdict(dict)
        for subject, topics in settings.SUBJECTS_AND_TOPICS.items():
            for topic in topics:
                # Generate keywords from the topic name itself
                keywords = [topic.lower()] + re.findall(r'\b\w+\b', topic.lower())
                topic_keywords[subject][topic] = list(set(kw for kw in keywords if len(kw) > 2))
        
        return topic_keywords

        # Load from file if exists
        topic_file = settings.METADATA_DIR / "topic_keywords.json"
        if topic_file.exists():
            try:
                with open(topic_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load topic keywords: {e}")
        
        return topic_keywords
    
    def _load_synonyms(self) -> Dict[str, List[str]]:
        """Load synonyms for common terms"""
        synonyms = {
            "cpu": ["processor", "microprocessor", "central processing unit"],
            "memory": ["storage", "ram", "main memory"],
            "algorithm": ["procedure", "method", "technique"],
            "database": ["db", "data store", "repository"],
            "network": ["networking", "communication", "internet"],
            "software": ["program", "application", "system"],
            "hardware": ["device", "equipment", "machine"],
            "programming": ["coding", "development", "software development"],
            "analysis": ["evaluation", "assessment", "examination"],
            "design": ["architecture", "structure", "plan"],
            "implementation": ["execution", "realization", "development"],
            "testing": ["verification", "validation", "quality assurance"],
            "security": ["protection", "safety", "defense"],
            "performance": ["efficiency", "speed", "throughput"],
            "optimization": ["improvement", "enhancement", "tuning"],
            "complexity": ["difficulty", "intricacy", "sophistication"],
            "interface": ["ui", "gui", "user interface"],
            "protocol": ["standard", "convention", "procedure"],
            "synchronization": ["coordination", "timing", "alignment"],
            "concurrency": ["parallelism", "simultaneous", "multithreading"]
        }
        return synonyms
    
    def _load_stop_words(self) -> Set[str]:
        """Load common stop words"""
        return {
            "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "is", "are", "was", "were", "be",
            "been", "being", "have", "has", "had", "do", "does", "did",
            "will", "would", "should", "could", "can", "may", "might",
            "must", "shall", "what", "which", "who", "whom", "whose",
            "this", "that", "these", "those", "am", "is", "are", "was",
            "were", "been", "being", "have", "has", "had", "do", "does",
            "did", "shall", "will", "should", "would", "may", "might",
            "must", "can", "could"
        }
    
    def map_to_subject(self, text: str) -> List[Tuple[str, float]]:
        """
        Map text to subjects based on keyword matching
        
        Args:
            text: Input text
            
        Returns:
            List of (subject, confidence_score) tuples
        """
        text_lower = text.lower()
        scores = {}
        
        for subject, keywords in self.subject_keywords.items():
            score = 0
            total_weight = 0
            
            for keyword in keywords:
                # Check for exact match
                if keyword in text_lower:
                    # Weight by keyword length (longer keywords are more specific)
                    weight = len(keyword.split())
                    score += weight
                    total_weight += weight
            
            # Also check synonyms
            for keyword in keywords:
                for word in keyword.split():
                    if word in self.synonyms:
                        for synonym in self.synonyms[word]:
                            if synonym in text_lower:
                                score += 1
                                total_weight += 1
            
            if total_weight > 0:
                # Normalize score
                normalized_score = score / (total_weight + 1)
                
                # Bonus for multiple keyword matches
                if score > 3:
                    normalized_score = min(normalized_score * 1.5, 1.0)
                
                scores[subject] = normalized_score
        
        # Sort by score descending
        sorted_scores = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_scores[:3]  # Return top 3 subjects
    
    def map_to_topic(self, text: str, subject: str) -> List[Tuple[str, float]]:
        """
        Map text to topics within a subject
        
        Args:
            text: Input text
            subject: Target subject
            
        Returns:
            List of (topic, confidence_score) tuples
        """
        if subject not in self.topic_keywords:
            return []
        
        text_lower = text.lower()
        scores = {}
        
        for topic, keywords in self.topic_keywords[subject].items():
            score = 0
            total_weight = 0
            
            for keyword in keywords:
                # Check for exact match
                if keyword in text_lower:
                    weight = len(keyword.split())
                    score += weight
                    total_weight += weight
            
            if total_weight > 0:
                normalized_score = score / (total_weight + 1)
                scores[topic] = normalized_score
        
        # If no direct matches, try partial matching
        if not scores:
            words = self._extract_keywords(text_lower)
            for topic, keywords in self.topic_keywords[subject].items():
                match_count = 0
                for keyword in keywords:
                    for kw in keyword.split():
                        if kw in words:
                            match_count += 1
                            break
                if match_count > 0:
                    scores[topic] = match_count / len(keywords)
        
        # Sort by score descending
        sorted_scores = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return sorted_scores[:3]  # Return top 3 topics
    
    def _extract_keywords(self, text: str) -> Set[str]:
        """Extract meaningful keywords from text"""
        # Remove punctuation and split
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        
        # Remove stop words and short words
        filtered = {
            word for word in words 
            if word not in self.stop_words and len(word) > 2
        }
        
        # Add bigrams and trigrams
        bigrams = [' '.join(words[i:i+2]) for i in range(len(words)-1)]
        trigrams = [' '.join(words[i:i+3]) for i in range(len(words)-2)]
        
        filtered.update(bigrams)
        filtered.update(trigrams)
        
        return filtered
    
    def expand_keywords(self, topic: str, subject: str) -> List[str]:
        """Expand topic keywords with related terms"""
        if subject not in self.topic_keywords:
            return []
        
        if topic not in self.topic_keywords[subject]:
            return []
        
        keywords = self.topic_keywords[subject][topic]
        expanded = set(keywords)
        
        # Add synonyms
        for keyword in keywords:
            for word in keyword.split():
                if word in self.synonyms:
                    for synonym in self.synonyms[word]:
                        expanded.add(keyword.replace(word, synonym))
        
        return list(expanded)
    
    def generate_keyword_patterns(self) -> Dict[str, Dict[str, List[str]]]:
        """Generate regex patterns for keyword matching"""
        patterns = {}
        
        for subject, topics in self.topic_keywords.items():
            patterns[subject] = {}
            for topic, keywords in topics.items():
                topic_patterns = []
                for keyword in keywords:
                    # Create regex pattern allowing for word variations
                    pattern = r'\b' + re.escape(keyword) + r'\b'
                    topic_patterns.append(pattern)
                patterns[subject][topic] = topic_patterns
        
        return patterns
    
    def save_mappings(self, output_dir: Path):
        """Save keyword mappings to JSON files"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save subject keywords
        subject_file = output_dir / "subject_keywords.json"
        with open(subject_file, 'w', encoding='utf-8') as f:
            json.dump(self.subject_keywords, f, indent=2, ensure_ascii=False)
        
        # Save topic keywords
        topic_file = output_dir / "topic_keywords.json"
        with open(topic_file, 'w', encoding='utf-8') as f:
            json.dump(self.topic_keywords, f, indent=2, ensure_ascii=False)
        
        # Save synonyms
        synonym_file = output_dir / "synonyms.json"
        with open(synonym_file, 'w', encoding='utf-8') as f:
            json.dump(self.synonyms, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Keyword mappings saved to {output_dir}")
    
    def load_mappings(self, input_dir: Path):
        """Load keyword mappings from JSON files"""
        subject_file = input_dir / "subject_keywords.json"
        topic_file = input_dir / "topic_keywords.json"
        synonym_file = input_dir / "synonyms.json"
        
        if subject_file.exists():
            with open(subject_file, 'r', encoding='utf-8') as f:
                self.subject_keywords = json.load(f)
        
        if topic_file.exists():
            with open(topic_file, 'r', encoding='utf-8') as f:
                self.topic_keywords = json.load(f)
        
        if synonym_file.exists():
            with open(synonym_file, 'r', encoding='utf-8') as f:
                self.synonyms = json.load(f)
        
        logger.info(f"Keyword mappings loaded from {input_dir}")
    
    def get_subject_hierarchy(self) -> Dict[str, List[str]]:
        """Get hierarchical structure of subjects and topics"""
        hierarchy = {}
        for subject, topics in self.topic_keywords.items():
            hierarchy[subject] = list(topics.keys())
        return hierarchy
    
    def analyze_text_coverage(self, text: str) -> Dict[str, Dict[str, float]]:
        """
        Analyze which subjects and topics are covered in text
        
        Returns:
            Dictionary of subjects with topic coverage percentages
        """
        text_lower = text.lower()
        coverage = {}
        
        for subject, topics in self.topic_keywords.items():
            subject_coverage = {}
            total_keywords = 0
            matched_keywords = 0
            
            for topic, keywords in topics.items():
                topic_matches = 0
                for keyword in keywords:
                    total_keywords += 1
                    if keyword in text_lower:
                        matched_keywords += 1
                        topic_matches += 1
                
                if len(keywords) > 0:
                    subject_coverage[topic] = topic_matches / len(keywords)
            
            if total_keywords > 0:
                coverage[subject] = {
                    "topics": subject_coverage,
                    "overall_coverage": matched_keywords / total_keywords
                }
        
        return coverage