"""
Syllabus matcher for aligning questions with syllabus topics
"""

import re
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from difflib import SequenceMatcher
import numpy as np
from rapidfuzz import fuzz, process

from app.core.config import settings
from app.core.logger import logger
from app.classification.keyword_mapper import KeywordMapper

class SyllabusMatcher:
    """
    Matches questions with syllabus topics and units
    """
    
    def __init__(self):
        self.keyword_mapper = KeywordMapper()
        self.syllabus = self._load_syllabus()
        self.unit_patterns = self._load_unit_patterns()
        
    def _load_syllabus(self) -> Dict[str, Dict]:
        """Load syllabus structure for subjects"""
        syllabus = {
            "Computer Organization and Architecture": {
                "units": {
                    "Unit 1": {
                        "title": "Basic Computer Organization",
                        "topics": [
                            "Instruction Set Architecture",
                            "CPU design",
                            "ALU",
                            "Control Unit"
                        ],
                        "weightage": 15
                    },
                    "Unit 2": {
                        "title": "Processor Design",
                        "topics": [
                            "Pipelining",
                            "RISC",
                            "CISC",
                            "Performance metrics"
                        ],
                        "weightage": 20
                    },
                    "Unit 3": {
                        "title": "Memory Systems",
                        "topics": [
                            "Cache memory",
                            "Virtual memory",
                            "Addressing modes"
                        ],
                        "weightage": 25
                    },
                    "Unit 4": {
                        "title": "Input/Output Organization",
                        "topics": [
                            "Instruction cycle",
                            "I/O organization"
                        ],
                        "weightage": 20
                    },
                    "Unit 5": {
                        "title": "Advanced Topics",
                        "topics": [
                            "Advanced architectures",
                            "Parallel processing"
                        ],
                        "weightage": 20
                    }
                },
                "total_units": 5,
                "total_weightage": 100
            },
            "Database Management Systems": {
                "units": {
                    "Unit 1": {
                        "title": "Introduction to Databases",
                        "topics": [
                            "ER modeling",
                            "Relational model"
                        ],
                        "weightage": 15
                    },
                    "Unit 2": {
                        "title": "SQL and Query Processing",
                        "topics": [
                            "SQL",
                            "Query optimization"
                        ],
                        "weightage": 25
                    },
                    "Unit 3": {
                        "title": "Database Design",
                        "topics": [
                            "Normalization"
                        ],
                        "weightage": 20
                    },
                    "Unit 4": {
                        "title": "Transaction Management",
                        "topics": [
                            "Transactions",
                            "ACID properties",
                            "Concurrency control",
                            "Deadlocks"
                        ],
                        "weightage": 25
                    },
                    "Unit 5": {
                        "title": "Advanced Topics",
                        "topics": [
                            "Indexing",
                            "Recovery techniques"
                        ],
                        "weightage": 15
                    }
                },
                "total_units": 5,
                "total_weightage": 100
            },
            # Add other subjects similarly...
            # For brevity, I'll show structure for a few subjects
        }
        
        # Load from file if exists
        syllabus_file = settings.METADATA_DIR / "syllabus" / "syllabus_structure.json"
        if syllabus_file.exists():
            try:
                with open(syllabus_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load syllabus: {e}")
        
        return syllabus
    
    def _load_unit_patterns(self) -> Dict[str, List[str]]:
        """Load patterns for identifying units in questions"""
        return {
            "Unit": ["unit", "module", "chapter", "part"],
            "Topic": ["topic", "concept", "theme"],
            "Section": ["section", "division", "segment"]
        }
    
    def match_question_to_syllabus(
        self, 
        question_text: str, 
        subject: str
    ) -> Dict[str, any]:
        """
        Match a question to syllabus units and topics
        
        Args:
            question_text: The question text
            subject: The subject
            
        Returns:
            Dictionary with matching information
        """
        if subject not in self.syllabus:
            return {"error": f"Syllabus not found for subject: {subject}"}
        
        # Extract keywords from question
        keywords = self.keyword_mapper._extract_keywords(question_text.lower())
        
        # Match with syllabus topics
        unit_matches = []
        topic_matches = []
        
        for unit_name, unit_data in self.syllabus[subject]["units"].items():
            unit_score = 0
            matched_topics = []
            
            for topic in unit_data["topics"]:
                topic_score = self._calculate_topic_match_score(
                    question_text, 
                    topic, 
                    keywords
                )
                
                if topic_score > 0.3:  # Threshold
                    matched_topics.append({
                        "topic": topic,
                        "score": topic_score
                    })
                    unit_score += topic_score
            
            if unit_score > 0 or matched_topics:
                # Calculate unit weight in question
                unit_weight = (unit_score / len(unit_data["topics"])) * unit_data["weightage"]
                
                unit_matches.append({
                    "unit": unit_name,
                    "title": unit_data["title"],
                    "score": unit_score,
                    "weight": unit_weight,
                    "topics": matched_topics
                })
        
        # Sort by score descending
        unit_matches.sort(key=lambda x: x["score"], reverse=True)
        
        # Identify primary unit (highest score)
        primary_unit = unit_matches[0] if unit_matches else None
        
        # Calculate coverage percentage
        total_possible_score = sum(
            len(unit_data["topics"]) 
            for unit_data in self.syllabus[subject]["units"].values()
        )
        total_score = sum(unit["score"] for unit in unit_matches)
        coverage_percentage = (total_score / total_possible_score * 100) if total_possible_score > 0 else 0
        
        return {
            "subject": subject,
            "question": question_text[:100] + "...",  # Truncated
            "unit_matches": unit_matches,
            "primary_unit": primary_unit,
            "coverage_percentage": coverage_percentage,
            "syllabus_alignment": self._calculate_alignment_score(unit_matches),
            "suggested_topics": self._suggest_topics(question_text, subject)
        }
    
    def _calculate_topic_match_score(
        self, 
        question_text: str, 
        topic: str, 
        keywords: Set[str]
    ) -> float:
        """Calculate match score between question and topic"""
        # Convert topic to lowercase for comparison
        topic_lower = topic.lower()
        
        # Direct keyword matching
        if topic_lower in question_text.lower():
            return 1.0
        
        # Check for topic keywords
        topic_words = set(topic_lower.split())
        common_words = topic_words.intersection(keywords)
        
        if common_words:
            return len(common_words) / len(topic_words)
        
        # Use fuzzy matching
        best_score = 0
        for keyword in keywords:
            score = fuzz.partial_ratio(topic_lower, keyword)
            if score > best_score:
                best_score = score
        
        return best_score / 100  # Normalize to 0-1
    
    def _calculate_alignment_score(self, unit_matches: List[Dict]) -> float:
        """Calculate overall syllabus alignment score"""
        if not unit_matches:
            return 0.0
        
        # Weight by unit scores
        total_score = sum(unit["score"] for unit in unit_matches)
        max_possible = len(unit_matches)  # Assuming each unit could score 1
        
        alignment = total_score / max_possible if max_possible > 0 else 0
        
        # Apply penalty for multiple unit matches (should focus on 1-2 units)
        if len(unit_matches) > 2:
            alignment *= 0.8
        elif len(unit_matches) > 3:
            alignment *= 0.6
        
        return min(alignment, 1.0)
    
    def _suggest_topics(self, question_text: str, subject: str) -> List[Dict]:
        """Suggest topics that should be covered based on question"""
        if subject not in self.syllabus:
            return []
        
        suggestions = []
        
        # Get all topics in subject
        all_topics = []
        for unit_data in self.syllabus[subject]["units"].values():
            all_topics.extend(unit_data["topics"])
        
        # Check which topics are NOT mentioned
        question_lower = question_text.lower()
        mentioned_topics = []
        
        for topic in all_topics:
            if topic.lower() in question_lower:
                mentioned_topics.append(topic)
        
        # Find related topics that should be included
        for mentioned in mentioned_topics:
            for unit_data in self.syllabus[subject]["units"].values():
                if mentioned in unit_data["topics"]:
                    # Suggest other topics from same unit
                    for topic in unit_data["topics"]:
                        if topic != mentioned and topic not in mentioned_topics:
                            suggestions.append({
                                "topic": topic,
                                "reason": f"Related to '{mentioned}' in same unit",
                                "priority": "high"
                            })
        
        # Remove duplicates
        unique_suggestions = []
        seen = set()
        for suggestion in suggestions:
            if suggestion["topic"] not in seen:
                seen.add(suggestion["topic"])
                unique_suggestions.append(suggestion)
        
        return unique_suggestions[:5]  # Return top 5 suggestions
    
    def analyze_syllabus_coverage(
        self, 
        questions: List[Dict], 
        subject: str
    ) -> Dict[str, any]:
        """
        Analyze syllabus coverage by a set of questions
        
        Args:
            questions: List of question dictionaries with 'text' key
            subject: The subject
            
        Returns:
            Syllabus coverage analysis
        """
        if subject not in self.syllabus:
            return {"error": f"Syllabus not found for subject: {subject}"}
        
        # Initialize coverage tracking
        unit_coverage = {}
        topic_coverage = {}
        
        for unit_name, unit_data in self.syllabus[subject]["units"].items():
            unit_coverage[unit_name] = {
                "title": unit_data["title"],
                "weightage": unit_data["weightage"],
                "topics_covered": set(),
                "questions_count": 0,
                "total_topics": len(unit_data["topics"])
            }
            
            for topic in unit_data["topics"]:
                topic_coverage[topic] = {
                    "unit": unit_name,
                    "questions_count": 0,
                    "questions": []
                }
        
        # Analyze each question
        for i, question in enumerate(questions):
            question_text = question.get("text", "") or question.get("clean_text", "")
            
            # Match question to syllabus
            match_result = self.match_question_to_syllabus(question_text, subject)
            
            if "unit_matches" in match_result:
                for unit_match in match_result["unit_matches"]:
                    unit_name = unit_match["unit"]
                    if unit_name in unit_coverage:
                        unit_coverage[unit_name]["questions_count"] += 1
                        
                        # Track covered topics
                        for topic_match in unit_match["topics"]:
                            topic = topic_match["topic"]
                            if topic in topic_coverage:
                                unit_coverage[unit_name]["topics_covered"].add(topic)
                                topic_coverage[topic]["questions_count"] += 1
                                topic_coverage[topic]["questions"].append({
                                    "index": i,
                                    "score": topic_match["score"],
                                    "text": question_text[:50] + "..."
                                })
        
        # Calculate coverage percentages
        total_questions = len(questions)
        analysis = {
            "subject": subject,
            "total_questions": total_questions,
            "units": {},
            "topics": {},
            "overall_coverage": 0.0,
            "coverage_gaps": []
        }
        
        total_coverage_score = 0
        total_possible_coverage = 0
        
        for unit_name, coverage_data in unit_coverage.items():
            # Calculate unit coverage
            topics_covered = len(coverage_data["topics_covered"])
            total_topics = coverage_data["total_topics"]
            topic_coverage_pct = (topics_covered / total_topics * 100) if total_topics > 0 else 0
            
            # Calculate question distribution
            question_pct = (coverage_data["questions_count"] / total_questions * 100) if total_questions > 0 else 0
            
            # Calculate weightage alignment
            expected_questions = (coverage_data["weightage"] / 100) * total_questions
            alignment = (coverage_data["questions_count"] / expected_questions) if expected_questions > 0 else 0
            
            analysis["units"][unit_name] = {
                "title": coverage_data["title"],
                "weightage": coverage_data["weightage"],
                "topics_covered": topics_covered,
                "total_topics": total_topics,
                "topic_coverage_percentage": topic_coverage_pct,
                "questions_count": coverage_data["questions_count"],
                "question_percentage": question_pct,
                "expected_questions": round(expected_questions, 1),
                "alignment_score": round(alignment, 2),
                "status": "good" if 0.8 <= alignment <= 1.2 else "under" if alignment < 0.8 else "over"
            }
            
            total_coverage_score += topic_coverage_pct * (coverage_data["weightage"] / 100)
            total_possible_coverage += coverage_data["weightage"]
        
        # Calculate overall coverage
        if total_possible_coverage > 0:
            analysis["overall_coverage"] = total_coverage_score
        
        # Identify coverage gaps
        for topic, coverage_data in topic_coverage.items():
            if coverage_data["questions_count"] == 0:
                analysis["coverage_gaps"].append({
                    "topic": topic,
                    "unit": coverage_data["unit"],
                    "priority": "high"
                })
        
        # Sort gaps by unit weightage
        analysis["coverage_gaps"].sort(
            key=lambda x: next(
                (u["weightage"] for u in analysis["units"].values() if u["title"] == x["unit"]), 
                0
            ),
            reverse=True
        )
        
        return analysis
    
    def generate_study_plan(
        self, 
        syllabus_coverage: Dict, 
        available_time_hours: int = 40
    ) -> Dict[str, any]:
        """
        Generate a study plan based on syllabus coverage analysis
        
        Args:
            syllabus_coverage: Output from analyze_syllabus_coverage
            available_time_hours: Total study hours available
            
        Returns:
            Study plan with time allocation
        """
        study_plan = {
            "total_hours": available_time_hours,
            "units": [],
            "daily_schedule": [],
            "recommendations": []
        }
        
        # Allocate time based on weightage and coverage gaps
        total_weightage = sum(
            unit["weightage"] for unit in syllabus_coverage["units"].values()
        )
        
        for unit_name, unit_data in syllabus_coverage["units"].items():
            # Base allocation by weightage
            base_hours = (unit_data["weightage"] / total_weightage) * available_time_hours
            
            # Adjust based on coverage gaps
            if unit_data["status"] == "under":
                # Under-covered unit, allocate more time
                adjusted_hours = base_hours * 1.3
                recommendation = "Focus more - under-covered"
            elif unit_data["status"] == "over":
                # Over-covered unit, allocate less time
                adjusted_hours = base_hours * 0.8
                recommendation = "Revise briefly - well covered"
            else:
                adjusted_hours = base_hours
                recommendation = "Standard coverage"
            
            # Round to nearest 0.5 hour
            adjusted_hours = round(adjusted_hours * 2) / 2
            
            study_plan["units"].append({
                "unit": unit_name,
                "title": unit_data["title"],
                "allocated_hours": adjusted_hours,
                "weightage": unit_data["weightage"],
                "coverage_status": unit_data["status"],
                "recommendation": recommendation,
                "topics_to_focus": self._get_topics_to_focus(unit_name, syllabus_coverage)
            })
        
        # Generate daily schedule (assuming 2-hour study sessions)
        hours_allocated = sum(unit["allocated_hours"] for unit in study_plan["units"])
        session_hours = 2
        total_sessions = int(hours_allocated / session_hours)
        
        daily_schedule = []
        for day in range(1, total_sessions + 1):
            daily_schedule.append({
                "day": day,
                "session": f"Session {day}",
                "duration_hours": session_hours,
                "focus": f"Unit {((day-1) % len(study_plan['units'])) + 1}",
                "topics": study_plan["units"][(day-1) % len(study_plan["units"])]["topics_to_focus"][:3]
            })
        
        study_plan["daily_schedule"] = daily_schedule
        
        # Add general recommendations
        study_plan["recommendations"] = [
            "Focus on topics with zero question coverage",
            "Practice questions from under-covered units",
            "Review high-weightage units thoroughly",
            "Take mock tests to identify weak areas"
        ]
        
        return study_plan
    
    def _get_topics_to_focus(self, unit_name: str, syllabus_coverage: Dict) -> List[str]:
        """Get topics that need focus in a unit"""
        topics_to_focus = []
        
        # Find topics in this unit that have no coverage
        for gap in syllabus_coverage.get("coverage_gaps", []):
            if gap["unit"] == unit_name:
                topics_to_focus.append(gap["topic"])
        
        return topics_to_focus
    
    def save_syllabus_analysis(
        self, 
        analysis: Dict, 
        output_path: Path
    ):
        """Save syllabus analysis to JSON file"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Syllabus analysis saved to {output_path}")