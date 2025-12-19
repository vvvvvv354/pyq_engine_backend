from fastapi import APIRouter, HTTPException, Depends, Query, Path, Body
from typing import List, Optional, Dict, Any
from app.database.connection import get_db
from app.database.crud_operations import CRUDOperations
from app.database.models import Question

router = APIRouter(prefix="/questions", tags=["Questions"])

@router.get("/")
async def get_questions(
    search: Optional[str] = Query(None, description="Search text"),
    branch: Optional[str] = Query(None, description="Branch filter"),
    semester: Optional[int] = Query(None, description="Semester filter"),
    subject: Optional[str] = Query(None, description="Subject filter"),
    topic: Optional[str] = Query(None, description="Topic filter"),
    difficulty: Optional[str] = Query(None, description="Difficulty filter"),
    min_marks: Optional[int] = Query(None, description="Minimum marks"),
    max_marks: Optional[int] = Query(None, description="Maximum marks"),
    year_from: Optional[int] = Query(None, description="From year"),
    year_to: Optional[int] = Query(None, description="To year"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0)
):
    """Search and filter questions"""
    with get_db() as db:
        crud = CRUDOperations(db)
        
        results = crud.search_questions(
            search_text=search,
            branch=branch,
            semester=semester,
            subject=subject,
            topic=topic,
            difficulty=difficulty,
            min_marks=min_marks,
            max_marks=max_marks,
            year_from=year_from,
            year_to=year_to,
            limit=limit,
            offset=offset
        )
        
        return {
            "questions": [q.to_dict() for q in results['results']],
            "total": results['total'],
            "limit": limit,
            "offset": offset
        }

@router.get("/{question_id}")
async def get_question(question_id: str):
    """Get question by ID"""
    with get_db() as db:
        crud = CRUDOperations(db)
        question = crud.get_by_field(Question, 'question_id', question_id)
        
        if not question:
            raise HTTPException(404, "Question not found")
        
        # Get similar questions
        similar = crud.get_all(
            Question, 
            filters={'topic': question.topic, 'subject': question.subject},
            limit=5
        )
        
        return {
            "question": question.to_dict(),
            "similar_questions": [q.to_dict() for q in similar if q.id != question.id]
        }

@router.get("/{question_id}/analysis")
async def analyze_question(question_id: str):
    """Get detailed analysis of a question"""
    with get_db() as db:
        crud = CRUDOperations(db)
        question = crud.get_by_field(Question, 'question_id', question_id)
        
        if not question:
            raise HTTPException(404, "Question not found")
        
        # Get frequency across years
        similar = crud.get_all(
            Question,
            filters={
                'topic': question.topic,
                'subject': question.subject,
                'marks': question.marks
            }
        )
        
        years = [q.year for q in similar]
        frequency = len(years)
        
        # Calculate probability (simplified)
        probability = min(frequency / 5, 1.0)  # Normalize
        
        return {
            "question": question.to_dict(),
            "analysis": {
                "frequency": frequency,
                "years_appeared": sorted(set(years)),
                "probability_score": probability,
                "topic_weightage": "N/A",  # Would require topic analysis
                "difficulty_consistency": "N/A"
            }
        }