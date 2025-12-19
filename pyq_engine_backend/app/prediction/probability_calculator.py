import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict, Counter
from datetime import datetime
import statistics
from scipy import stats

from app.core.config import settings
from app.core.logger import logger

class ProbabilityCalculator:
    """
    Calculate probabilities for questions appearing in future exams
    """
    
    def __init__(self, 
                 recency_weight: float = 0.3,
                 frequency_weight: float = 0.4,
                 difficulty_weight: float = 0.1,
                 marks_weight: float = 0.2):
        
        self.recency_weight = recency_weight
        self.frequency_weight = frequency_weight
        self.difficulty_weight = difficulty_weight
        self.marks_weight = marks_weight
        
        # Difficulty mapping to weights
        self.difficulty_weights = {
            'easy': 0.3,
            'medium': 0.5,
            'hard': 0.7
        }
    
    def calculate_question_probabilities(
        self, 
        questions: List[Dict[str, Any]],
        current_year: int
    ) -> List[Dict[str, Any]]:
        """
        Calculate probabilities for each question
        
        Args:
            questions: List of question dictionaries
            current_year: Current year for recency calculation
            
        Returns:
            List of questions with probability scores
        """
        if not questions:
            return []
        
        # Group by question similarity (simplified)
        question_groups = self._group_similar_questions(questions)
        
        # Calculate base probabilities
        probabilities = []
        
        for group_id, group_questions in question_groups.items():
            if not group_questions:
                continue
            
            # Calculate group statistics
            group_stats = self._calculate_group_stats(group_questions, current_year)
            
            # Calculate probability for this group
            probability = self._calculate_group_probability(group_stats)
            
            # Assign probability to each question in group
            for question in group_questions:
                question['probability_score'] = probability
                question['frequency'] = group_stats['frequency']
                question['last_appeared'] = group_stats['last_year']
                question['years_appeared'] = group_stats['years']
                
                probabilities.append(question)
        
        # Normalize probabilities
        probabilities = self._normalize_probabilities(probabilities)
        
        return probabilities
    
    def _group_similar_questions(self, questions: List[Dict[str, Any]]) -> Dict[str, List[Dict]]:
        """Group similar questions using topic and keyword matching"""
        groups = defaultdict(list)
        
        for question in questions:
            # Create group key based on topic and main keywords
            topic = question.get('topic', 'unknown')
            keywords = question.get('keywords', [])
            
            if keywords:
                # Use first 2 keywords for grouping
                key_words = '_'.join(keywords[:2])
                group_key = f"{topic}_{key_words}"
            else:
                # Use question hash as fallback
                text_hash = hash(question.get('clean_text', '')[:50])
                group_key = f"{topic}_{text_hash}"
            
            groups[group_key].append(question)
        
        return dict(groups)
    
    def _calculate_group_stats(self, questions: List[Dict[str, Any]], current_year: int) -> Dict[str, Any]:
        """Calculate statistics for a group of similar questions"""
        years = [q.get('year', current_year - 1) for q in questions]
        difficulties = [q.get('difficulty', 'medium') for q in questions]
        marks_list = [q.get('marks', 0) for q in questions]
        
        # Calculate frequency
        frequency = len(questions)
        
        # Calculate recency
        last_year = max(years) if years else current_year - 1
        recency = 1.0 / (1 + (current_year - last_year))
        
        # Calculate average marks
        avg_marks = statistics.mean(marks_list) if marks_list else 0
        
        # Calculate difficulty score
        difficulty_scores = [self.difficulty_weights.get(d.lower(), 0.5) for d in difficulties]
        avg_difficulty = statistics.mean(difficulty_scores) if difficulty_scores else 0.5
        
        # Calculate pattern (year gaps)
        if len(years) >= 3:
            years_sorted = sorted(set(years))
            gaps = [years_sorted[i+1] - years_sorted[i] for i in range(len(years_sorted)-1)]
            avg_gap = statistics.mean(gaps) if gaps else 2
            
            # Check if due (appeared every N years)
            last_appearance = current_year - last_year
            is_due = last_appearance >= avg_gap
        else:
            avg_gap = 2  # Default gap
            is_due = True
        
        return {
            'frequency': frequency,
            'recency': recency,
            'avg_marks': avg_marks,
            'avg_difficulty': avg_difficulty,
            'last_year': last_year,
            'years': years,
            'avg_gap': avg_gap,
            'is_due': is_due,
            'question_count': len(questions)
        }
    
    def _calculate_group_probability(self, stats: Dict[str, Any]) -> float:
        """Calculate probability score for a group"""
        # Frequency component (more frequent = higher probability)
        freq_score = min(stats['frequency'] / 5, 1.0)  # Normalize to max 5 appearances
        
        # Recency component (more recent = higher probability)
        recency_score = stats['recency']
        
        # Difficulty component (medium difficulty = highest probability)
        diff_score = 1.0 - abs(stats['avg_difficulty'] - 0.5)  # Distance from 0.5
        
        # Marks component (common marks = higher probability)
        if 0 < stats['avg_marks'] <= 10:
            marks_score = 0.7  # Common marks range
        else:
            marks_score = 0.3
        
        # Pattern component (if due, higher probability)
        pattern_score = 1.0 if stats['is_due'] else 0.5
        
        # Calculate weighted probability
        probability = (
            self.frequency_weight * freq_score +
            self.recency_weight * recency_score +
            self.difficulty_weight * diff_score +
            self.marks_weight * marks_score
        ) * pattern_score
        
        # Apply sigmoid function for smoothing
        probability = 1 / (1 + np.exp(-10 * (probability - 0.5)))
        
        return min(max(probability, 0.0), 1.0)
    
    def _normalize_probabilities(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize probabilities to 0-1 scale"""
        if not questions:
            return []
        
        probabilities = [q.get('probability_score', 0.0) for q in questions]
        
        if not probabilities:
            return questions
        
        min_prob = min(probabilities)
        max_prob = max(probabilities)
        
        # Avoid division by zero
        if max_prob == min_prob:
            return questions
        
        # Normalize to 0-1
        for i, question in enumerate(questions):
            prob = question.get('probability_score', 0.0)
            normalized = (prob - min_prob) / (max_prob - min_prob)
            question['probability_score'] = normalized
        
        return questions
    
    def predict_top_questions(
        self, 
        questions: List[Dict[str, Any]], 
        current_year: int,
        top_n: int = 20
    ) -> List[Dict[str, Any]]:
        """Predict top N most probable questions"""
        # Calculate probabilities
        questions_with_probs = self.calculate_question_probabilities(questions, current_year)
        
        # Sort by probability (descending)
        sorted_questions = sorted(
            questions_with_probs,
            key=lambda x: x.get('probability_score', 0.0),
            reverse=True
        )
        
        # Return top N
        return sorted_questions[:top_n]
    
    def analyze_topic_trends(
        self, 
        questions: List[Dict[str, Any]],
        current_year: int
    ) -> Dict[str, Any]:
        """Analyze topic trends and weightage"""
        # Group by topic
        topic_stats = defaultdict(lambda: {
            'questions': [],
            'years': [],
            'marks': [],
            'difficulties': []
        })
        
        for question in questions:
            topic = question.get('topic', 'Unknown')
            topic_stats[topic]['questions'].append(question)
            topic_stats[topic]['years'].append(question.get('year', current_year - 1))
            topic_stats[topic]['marks'].append(question.get('marks', 0))
            topic_stats[topic]['difficulties'].append(question.get('difficulty', 'medium'))
        
        # Calculate statistics for each topic
        analysis = {}
        
        for topic, stats in topic_stats.items():
            if not stats['questions']:
                continue
            
            # Calculate weightage
            total_questions = len(stats['questions'])
            total_marks = sum(stats['marks'])
            
            # Calculate frequency trend
            years = sorted(set(stats['years']))
            recent_years = [y for y in years if y >= current_year - 3]
            
            # Calculate difficulty distribution
            difficulty_counts = Counter(stats['difficulties'])
            
            analysis[topic] = {
                'total_questions': total_questions,
                'total_marks': total_marks,
                'weightage_percentage': (total_questions / len(questions)) * 100 if questions else 0,
                'appearance_years': years,
                'recent_appearance': len(recent_years) > 0,
                'difficulty_distribution': dict(difficulty_counts),
                'avg_marks': statistics.mean(stats['marks']) if stats['marks'] else 0,
                'trend': self._calculate_topic_trend(stats['years'], current_year)
            }
        
        # Sort topics by weightage
        sorted_analysis = dict(sorted(
            analysis.items(),
            key=lambda x: x[1]['weightage_percentage'],
            reverse=True
        ))
        
        return sorted_analysis
    
    def _calculate_topic_trend(self, years: List[int], current_year: int) -> str:
        """Calculate trend (increasing, decreasing, stable)"""
        if len(years) < 3:
            return "insufficient_data"
        
        # Count appearances in last 3 years vs previous years
        recent_years = [y for y in years if y >= current_year - 3]
        older_years = [y for y in years if y < current_year - 3]
        
        recent_count = len(recent_years)
        older_count = len(older_years)
        
        if older_count == 0:
            return "new_topic"
        
        # Calculate trend
        ratio = recent_count / older_count if older_count > 0 else 1
        
        if ratio > 1.5:
            return "increasing"
        elif ratio < 0.7:
            return "decreasing"
        else:
            return "stable"
    
    def generate_prediction_report(
        self, 
        predicted_questions: List[Dict[str, Any]],
        topic_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate comprehensive prediction report"""
        report = {
            'summary': {
                'total_predicted': len(predicted_questions),
                'avg_probability': 0.0,
                'marks_coverage': {},
                'difficulty_distribution': {}
            },
            'top_questions': predicted_questions[:10],  # Top 10
            'topic_recommendations': [],
            'exam_pattern_suggestions': {}
        }
        
        if not predicted_questions:
            return report
        
        # Calculate average probability
        probabilities = [q.get('probability_score', 0.0) for q in predicted_questions]
        report['summary']['avg_probability'] = statistics.mean(probabilities) if probabilities else 0.0
        
        # Calculate marks coverage
        marks_counts = Counter(q.get('marks', 0) for q in predicted_questions)
        report['summary']['marks_coverage'] = dict(marks_counts)
        
        # Calculate difficulty distribution
        difficulty_counts = Counter(q.get('difficulty', 'medium') for q in predicted_questions)
        report['summary']['difficulty_distribution'] = dict(difficulty_counts)
        
        # Generate topic recommendations
        for topic, stats in list(topic_analysis.items())[:5]:  # Top 5 topics
            recommendation = {
                'topic': topic,
                'weightage': stats['weightage_percentage'],
                'trend': stats['trend'],
                'suggested_focus': self._get_focus_recommendation(stats)
            }
            report['topic_recommendations'].append(recommendation)
        
        # Generate exam pattern suggestions
        report['exam_pattern_suggestions'] = self._suggest_exam_pattern(predicted_questions)
        
        return report
    
    def _get_focus_recommendation(self, topic_stats: Dict[str, Any]) -> str:
        """Get focus recommendation for a topic"""
        weightage = topic_stats['weightage_percentage']
        trend = topic_stats['trend']
        
        if weightage > 20:
            return "High priority - Core topic"
        elif weightage > 10:
            if trend == "increasing":
                return "Important - Trending upward"
            else:
                return "Important - Stable"
        elif weightage > 5:
            if trend == "decreasing":
                return "Moderate - Declining importance"
            else:
                return "Moderate"
        else:
            return "Low priority"
    
    def _suggest_exam_pattern(self, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Suggest exam pattern based on predicted questions"""
        # Group by marks
        marks_groups = defaultdict(list)
        for q in questions:
            marks = q.get('marks', 0)
            marks_groups[marks].append(q)
        
        # Calculate distribution
        total_questions = len(questions)
        pattern = {}
        
        for marks, q_list in marks_groups.items():
            if marks > 0:  # Skip questions with 0 marks
                percentage = (len(q_list) / total_questions) * 100
                pattern[f'{marks}_marks'] = {
                    'count': len(q_list),
                    'percentage': percentage,
                    'suggested_count': max(1, int(percentage / 10))  # Convert to approximate count
                }
        
        return pattern