from sqlalchemy.orm import Session
from sqlalchemy import and_, or_, func, desc, asc
from typing import List, Optional, Dict, Any, Union
from datetime import datetime, timedelta
import json

from app.core.logger import logger
from app.database.models import (
    QuestionPaper, Question, Topic, 
    Prediction, ModelPaper, UserQuery, Analytics,
    ExamType, DifficultyLevel
)

class CRUDOperations:
    """Database CRUD operations"""
    
    def __init__(self, db: Session):
        self.db = db
    
    # QuestionPaper operations
    def create_paper(self, paper_data: Dict) -> QuestionPaper:
        """Create a new question paper"""
        paper = QuestionPaper(**paper_data)
        self.db.add(paper)
        self.db.commit()
        self.db.refresh(paper)
        return paper
    
    def get_paper(self, paper_id: str) -> Optional[QuestionPaper]:
        """Get paper by ID"""
        return self.db.query(QuestionPaper).filter(QuestionPaper.paper_id == paper_id).first()
    
    def get_papers(
        self, 
        branch: Optional[str] = None,
        semester: Optional[int] = None,
        subject: Optional[str] = None,
        year: Optional[int] = None,
        exam_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[QuestionPaper]:
        """Get papers with filters"""
        query = self.db.query(QuestionPaper)
        
        if branch:
            query = query.filter(QuestionPaper.branch == branch)
        if semester:
            query = query.filter(QuestionPaper.semester == semester)
        if subject:
            query = query.filter(QuestionPaper.subject == subject)
        if year:
            query = query.filter(QuestionPaper.year == year)
        if exam_type:
            query = query.filter(QuestionPaper.exam_type == exam_type)
        
        query = query.order_by(desc(QuestionPaper.year), desc(QuestionPaper.created_at))
        return query.offset(offset).limit(limit).all()
    
    def update_paper(self, paper_id: str, update_data: Dict) -> Optional[QuestionPaper]:
        """Update paper"""
        paper = self.get_paper(paper_id)
        if not paper:
            return None
        
        for key, value in update_data.items():
            setattr(paper, key, value)
        
        paper.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(paper)
        return paper
    
    def delete_paper(self, paper_id: str) -> bool:
        """Delete paper and its questions"""
        paper = self.get_paper(paper_id)
        if not paper:
            return False
        
        # Delete associated questions
        self.db.query(Question).filter(Question.paper_id == paper.paper_id).delete()
        
        # Delete paper
        self.db.delete(paper)
        self.db.commit()
        return True
    
    # Question operations
    def create_question(self, question_data: Dict) -> Question:
        """Create a new question"""
        question = Question(**question_data)
        self.db.add(question)
        self.db.commit()
        self.db.refresh(question)
        return question
    
    def get_question(self, question_id: str) -> Optional[Question]:
        """Get question by ID"""
        return self.db.query(Question).filter(Question.question_id == question_id).first()
    
    def get_questions_by_paper(self, paper_id: str) -> List[Question]:
        """Get all questions for a paper"""
        paper = self.get_paper(paper_id)
        if not paper:
            return []
        
        return self.db.query(Question).filter(Question.paper_id == paper.paper_id).all()
    
    def search_questions(
        self,
        search_text: Optional[str] = None,
        branch: Optional[str] = None,
        semester: Optional[int] = None,
        subject: Optional[str] = None,
        topic: Optional[str] = None,
        difficulty: Optional[str] = None,
        min_marks: Optional[int] = None,
        max_marks: Optional[int] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        limit: int = 100,
        offset: int = 0
    ) -> Dict[str, Any]:
        """Advanced question search"""
        query = self.db.query(Question)
        
        # Join with QuestionPaper for filtering
        if any([branch, semester, subject, year_from, year_to]):
            query = query.join(QuestionPaper)
        
        # Text search
        if search_text:
            query = query.filter(
                or_(
                    Question.text.ilike(f"%{search_text}%"),
                    Question.clean_text.ilike(f"%{search_text}%")
                )
            )
        
        # Filters
        if branch:
            query = query.filter(QuestionPaper.branch == branch)
        if semester:
            query = query.filter(QuestionPaper.semester == semester)
        if subject:
            query = query.filter(QuestionPaper.subject == subject)
        if topic:
            query = query.filter(Question.topic == topic)
        if difficulty:
            query = query.filter(Question.difficulty == difficulty)
        if min_marks:
            query = query.filter(Question.marks >= min_marks)
        if max_marks:
            query = query.filter(Question.marks <= max_marks)
        if year_from:
            query = query.filter(QuestionPaper.year >= year_from)
        if year_to:
            query = query.filter(QuestionPaper.year <= year_to)
        
        # Get total count
        total = query.count()
        
        # Get results
        results = query.order_by(
            desc(Question.year), 
            Question.question_number
        ).offset(offset).limit(limit).all()
        
        return {
            "results": results,
            "total": total,
            "limit": limit,
            "offset": offset
        }
    
    def get_questions_for_prediction(
        self,
        branch: str,
        semester: int,
        subject: str,
        exam_type: Optional[str] = None
    ) -> List[Question]:
        """Get all historical questions for a subject to use for prediction."""
        query = self.db.query(Question).join(QuestionPaper).filter(
            QuestionPaper.branch == branch,
            QuestionPaper.semester == semester,
            QuestionPaper.subject == subject
        )
        return query.all()

    def get_similar_questions(
        self, 
        question: Question, 
        limit: int = 10
    ) -> List[Question]:
        """Find similar questions based on topic and keywords"""
        if not question.topic:
            return []
        
        query = self.db.query(Question).filter(
            Question.topic == question.topic,
            Question.id != question.id,
            Question.subject == question.subject
        )
        
        return query.order_by(desc(Question.year)).limit(limit).all()
    
    def update_question_probability(
        self, 
        question_id: str, 
        probability_score: float,
        frequency: Optional[int] = None
    ) -> Optional[Question]:
        """Update question probability score"""
        question = self.get_question(question_id)
        if not question:
            return None
        
        question.probability_score = probability_score
        if frequency is not None:
            question.frequency = frequency
        
        question.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(question)
        return question
    
    # Topic operations
    def create_topic(self, topic_data: Dict) -> Topic:
        """Create a new topic"""
        topic = Topic(**topic_data)
        self.db.add(topic)
        self.db.commit()
        self.db.refresh(topic)
        return topic
    
    def get_topic(self, topic_code: str) -> Optional[Topic]:
        """Get topic by code"""
        return self.db.query(Topic).filter(Topic.topic_code == topic_code).first()
    
    def get_topics_by_subject(self, subject: str) -> List[Topic]:
        """Get all topics for a subject"""
        return self.db.query(Topic).filter(Topic.subject == subject).all()
    
    def update_topic_stats(
        self, 
        topic_id: int, 
        questions_count: int, 
        marks_total: int
    ) -> Optional[Topic]:
        """Update topic statistics"""
        topic = self.db.query(Topic).filter(Topic.id == topic_id).first()
        if not topic:
            return None
        
        topic.total_questions += questions_count
        topic.total_marks += marks_total
        topic.frequency += 1
        
        # Recalculate weightage
        # This would need total questions count for the subject
        topic.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(topic)
        return topic
    
    # Prediction operations
    def create_prediction(self, prediction_data: Dict) -> Prediction:
        """Create a new prediction"""
        prediction = Prediction(**prediction_data)
        self.db.add(prediction)
        self.db.commit()
        self.db.refresh(prediction)
        return prediction
    
    def get_prediction(self, prediction_id: str) -> Optional[Prediction]:
        """Get prediction by ID"""
        return self.db.query(Prediction).filter(Prediction.prediction_id == prediction_id).first()
    
    def get_recent_predictions(
        self, 
        branch: Optional[str] = None,
        subject: Optional[str] = None,
        limit: int = 10
    ) -> List[Prediction]:
        """Get recent predictions"""
        query = self.db.query(Prediction)
        
        if branch:
            query = query.filter(Prediction.branch == branch)
        if subject:
            query = query.filter(Prediction.subject == subject)
        
        return query.order_by(desc(Prediction.created_at)).limit(limit).all()
    
    # Model Paper operations
    def create_model_paper(self, model_data: Dict) -> ModelPaper:
        """Create a new model paper"""
        model_paper = ModelPaper(**model_data)
        self.db.add(model_paper)
        self.db.commit()
        self.db.refresh(model_paper)
        return model_paper
    
    def get_model_paper(self, model_paper_id: str) -> Optional[ModelPaper]:
        """Get model paper by ID"""
        return self.db.query(ModelPaper).filter(ModelPaper.model_paper_id == model_paper_id).first()
    
    def get_model_papers(
        self, 
        branch: Optional[str] = None,
        subject: Optional[str] = None,
        limit: int = 20
    ) -> List[ModelPaper]:
        """Get model papers"""
        query = self.db.query(ModelPaper)
        
        if branch:
            query = query.filter(ModelPaper.branch == branch)
        if subject:
            query = query.filter(ModelPaper.subject == subject)
        
        return query.order_by(desc(ModelPaper.created_at)).limit(limit).all()
    
    # Analytics operations
    def log_user_query(self, query_data: Dict) -> UserQuery:
        """Log user search query"""
        query = UserQuery(**query_data)
        self.db.add(query)
        self.db.commit()
        self.db.refresh(query)
        return query
    
    def update_analytics(self, date: datetime, metrics: Dict) -> Analytics:
        """Update analytics for a date"""
        # Get or create analytics record for the date
        analytics = self.db.query(Analytics).filter(
            Analytics.date == date.date()
        ).first()
        
        if not analytics:
            analytics = Analytics(date=date.date(), hour=date.hour)
            self.db.add(analytics)
        
        # Update metrics
        for key, value in metrics.items():
            if hasattr(analytics, key):
                setattr(analytics, key, value)
        
        analytics.updated_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(analytics)
        return analytics
    
    # Statistics
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        stats = {
            "question_papers": self.db.query(QuestionPaper).count(),
            "questions": self.db.query(Question).count(),
            "topics": self.db.query(Topic).count(),
            "predictions": self.db.query(Prediction).count(),
            "model_papers": self.db.query(ModelPaper).count(),
            "processed_papers": self.db.query(QuestionPaper).filter(
                QuestionPaper.is_processed == True
            ).count(),
        }
        
        # Get subjects covered
        subjects = self.db.query(QuestionPaper.subject).distinct().all()
        stats["subjects_covered"] = [s[0] for s in subjects if s[0]]
        
        # Get years covered
        years = self.db.query(QuestionPaper.year).distinct().all()
        stats["years_covered"] = sorted([y[0] for y in years if y[0]])
        
        # Get average questions per paper
        if stats["question_papers"] > 0:
            avg_questions = self.db.query(func.avg(QuestionPaper.total_questions)).scalar()
            stats["average_questions_per_paper"] = round(avg_questions or 0, 2)
            
            avg_marks = self.db.query(func.avg(QuestionPaper.total_marks)).scalar()
            stats["average_marks_per_paper"] = round(avg_marks or 0, 2)
        
        return stats
    
    def get_topic_analysis(self, subject: str) -> Dict[str, Any]:
        """Get topic analysis for a subject"""
        # Get all questions for the subject
        questions = self.db.query(Question).join(QuestionPaper).filter(
            QuestionPaper.subject == subject
        ).all()
        
        if not questions:
            return {}
        
        # Analyze topics
        topic_stats = {}
        for question in questions:
            topic = question.topic or "Unknown"
            if topic not in topic_stats:
                topic_stats[topic] = {
                    "count": 0,
                    "total_marks": 0,
                    "years": set(),
                    "difficulties": {"easy": 0, "medium": 0, "hard": 0}
                }
            
            stats = topic_stats[topic]
            stats["count"] += 1
            stats["total_marks"] += question.marks or 0
            stats["years"].add(question.year)
            
            if question.difficulty:
                diff = question.difficulty.value if hasattr(question.difficulty, 'value') else question.difficulty
                if diff in stats["difficulties"]:
                    stats["difficulties"][diff] += 1
        
        # Convert sets to lists and calculate percentages
        total_questions = len(questions)
        for topic, stats in topic_stats.items():
            stats["years"] = sorted(list(stats["years"]))
            stats["weightage_percentage"] = (stats["count"] / total_questions) * 100
            stats["avg_marks_per_question"] = stats["total_marks"] / stats["count"] if stats["count"] > 0 else 0
        
        return topic_stats
    
    def get_yearly_trends(self, subject: str, topic: Optional[str] = None) -> Dict[int, Dict]:
        """Get yearly trends for a subject/topic"""
        query = self.db.query(
            QuestionPaper.year,
            func.count(Question.id).label('question_count'),
            func.sum(Question.marks).label('total_marks')
        ).join(Question).filter(QuestionPaper.subject == subject)
        
        if topic:
            query = query.filter(Question.topic == topic)
        
        results = query.group_by(QuestionPaper.year).order_by(QuestionPaper.year).all()
        
        trends = {}
        for year, count, marks in results:
            trends[year] = {
                "question_count": count,
                "total_marks": marks or 0,
                "avg_marks_per_question": marks / count if count > 0 else 0
            }
        
        return trends