from fastapi import APIRouter, HTTPException, Depends, Query, Path, Body
from typing import List, Optional, Dict, Any
from datetime import datetime
from app.database.connection import get_db
from app.database.crud_operations import CRUDOperations
from app.database.models import Question, Prediction, ModelPaper
from app.prediction.probability_calculator import ProbabilityCalculator
from app.prediction.model_paper_generator import ModelPaperGenerator

router = APIRouter(prefix="/predictions", tags=["Predictions"])

@router.get("/generate")
async def generate_predictions(
    branch: str = Query(..., description="Branch"),
    semester: int = Query(..., description="Semester"),
    subject: str = Query(..., description="Subject"),
    exam_type: str = Query("end_sem", description="Exam type"),
    year: int = Query(datetime.now().year, description="Year for prediction"),
    top_n: int = Query(20, description="Number of top questions to return")
):
    """Generate predictions for upcoming exam"""
    with get_db() as db:
        crud = CRUDOperations(db)
        
        # Get all questions for this subject
        questions = crud.get_all(
            Question,
            filters={'subject': subject, 'semester': semester, 'branch': branch}
        )
        
        if not questions:
            raise HTTPException(404, "No questions found for the given criteria")
        
        # Convert to dict for processing
        questions_dict = [q.to_dict() for q in questions]
        
        # Calculate probabilities
        calculator = ProbabilityCalculator()
        predicted = calculator.predict_top_questions(questions_dict, year, top_n)
        
        # Analyze topics
        topic_analysis = calculator.analyze_topic_trends(questions_dict, year)
        
        # Generate report
        report = calculator.generate_prediction_report(predicted, topic_analysis)
        
        # Save prediction to database
        prediction = Prediction(
            prediction_id=f"{branch}_{semester}_{subject}_{year}_{datetime.now().timestamp()}",
            branch=branch,
            semester=semester,
            subject=subject,
            exam_type=exam_type,
            year=year,
            predicted_questions=predicted,
            topics_weightage=topic_analysis,
            marks_distribution=report['exam_pattern_suggestions'],
            confidence_score=report['summary']['avg_probability'],
            model_version="1.0"
        )
        
        crud.create(prediction)
        
        return {
            "prediction_id": prediction.prediction_id,
            "summary": report['summary'],
            "top_questions": report['top_questions'],
            "topic_recommendations": report['topic_recommendations'],
            "exam_pattern": report['exam_pattern_suggestions']
        }

@router.get("/{prediction_id}")
async def get_prediction(prediction_id: str):
    """Get prediction by ID"""
    with get_db() as db:
        crud = CRUDOperations(db)
        prediction = crud.get_by_field(Prediction, 'prediction_id', prediction_id)
        
        if not prediction:
            raise HTTPException(404, "Prediction not found")
        
        return prediction.to_dict()

@router.post("/{prediction_id}/model-paper")
async def generate_model_paper(
    prediction_id: str,
    title: str = Body(..., embed=True),
    total_marks: int = Body(100, embed=True),
    duration: int = Body(180, embed=True)
):
    """Generate a model paper from predictions"""
    with get_db() as db:
        crud = CRUDOperations(db)
        prediction = crud.get_by_field(Prediction, 'prediction_id', prediction_id)
        
        if not prediction:
            raise HTTPException(404, "Prediction not found")
        
        # Generate model paper
        generator = ModelPaperGenerator()
        model_paper = generator.generate_paper(
            predicted_questions=prediction.predicted_questions,
            topic_analysis=prediction.topics_weightage,
            paper_title=title,
            branch=prediction.branch,
            semester=prediction.semester,
            subject=prediction.subject,
            total_marks=total_marks,
            duration=duration
        )
        
        # Save model paper
        model = ModelPaper(
            model_paper_id=f"MODEL_{prediction_id}_{datetime.now().timestamp()}",
            prediction_id=prediction.id,
            title=title,
            branch=prediction.branch,
            semester=prediction.semester,
            subject=prediction.subject,
            sections=model_paper['sections'],
            total_questions=model_paper['statistics']['total_questions'],
            total_marks=total_marks,
            duration=duration,
            topics_covered=model_paper['statistics']['topic_coverage'],
            difficulty_distribution=model_paper['statistics']['difficulty_distribution'],
            generation_strategy="balanced"
        )
        
        crud.create(model)
        
        # Generate PDF
        pdf_path = f"data/model_papers/{model.model_paper_id}.pdf"
        generator.generate_paper_pdf(model_paper, pdf_path)
        
        return {
            "model_paper_id": model.model_paper_id,
            "paper": model_paper,
            "pdf_url": f"/api/v1/model-papers/{model.model_paper_id}/pdf"
        }