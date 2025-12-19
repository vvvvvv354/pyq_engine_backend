from fastapi import APIRouter, HTTPException, Depends, Query, File, UploadFile
from typing import List, Optional, Dict, Any
import json
from pathlib import Path as PathLib
import shutil
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logger import logger
from app.database.connection import get_async_db
from app.database.crud_operations import CRUDOperations
from app.pdf_processing.pdf_extractor import PDFExtractor
from app.parsing.question_parser import QuestionParser
from app.classification.topic_classifier import TopicClassifier
from app.classification.difficulty_classifier import DifficultyClassifier
from app.database.models import QuestionPaper, Question
# from app.api.schemas import PaperResponse, PaperCreate # Assuming you have Pydantic schemas

router = APIRouter()

# Initialize components once to be reused across requests
pdf_extractor = PDFExtractor()
question_parser = QuestionParser()
# Classifiers might need to be initialized per-subject, so we do it inside the endpoint

@router.post("/upload")
async def upload_paper(
    file: UploadFile = File(...),
    branch: str = Query(..., description="Branch (CSE, ECE, etc.)"),
    semester: int = Query(..., description="Semester"),
    subject: str = Query(..., description="Subject"),
    year: int = Query(..., description="Year"),
    exam_type: str = Query(..., description="mid_sem, end_sem, supplementary"),
    title: Optional[str] = Query(None, description="Paper title"),
    db: AsyncSession = Depends(get_async_db)
):
    """Upload a new question paper PDF and process it"""
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    # Create directory structure
    branch_dir = settings.RAW_PDFS_DIR / branch.upper()
    sem_dir = branch_dir / f"sem{semester}"
    subject_dir = sem_dir / subject.upper()
    subject_dir.mkdir(parents=True, exist_ok=True)

    # Save uploaded file
    file_path = subject_dir / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    logger.info(f"File '{file.filename}' saved to '{file_path}'")

    try:
        # 1. Extract text from PDF
        text, pdf_metadata = pdf_extractor.extract_from_pdf(file_path)
        if not text:
            raise HTTPException(status_code=400, detail="Could not extract sufficient text from PDF")

        # 2. Parse questions from text
        paper_info = {
            'branch': branch, 'semester': semester, 'subject': subject, 'year': year,
            'exam_type': exam_type, 'title': title or f"{subject} {year} {exam_type}"
        }
        questions = question_parser.parse_text(text, paper_info)
        if not questions:
            raise HTTPException(status_code=400, detail="No questions could be parsed from the document.")

        # 3. Classify questions
        topic_classifier = TopicClassifier(subject)
        difficulty_classifier = DifficultyClassifier()
        
        for q in questions:
            q.topic, q.topic_confidence = topic_classifier.classify_question(q.text)
            q.difficulty, q.difficulty_confidence = difficulty_classifier.classify(q.text, q.marks)
            q.keywords = topic_classifier.extract_keywords(q.text)

        # 4. Save to database asynchronously
        crud = CRUDOperations(db)
        paper_id = f"{branch}_{semester}_{subject}_{year}_{exam_type}_{PathLib(file.filename).stem}"
        
        new_paper = QuestionPaper(
            paper_id=paper_id,
            title=paper_info['title'],
            branch=branch,
            semester=semester,
            subject=subject,
            subject_code=subject,  # TODO: Can be enhanced
            year=year,
            exam_type=exam_type,
            file_path=str(file_path),
            file_size=file_path.stat().st_size,
            pages=pdf_metadata.get('pages', 0),
            is_scanned=pdf_metadata.get('is_scanned', False),
            extraction_method=pdf_metadata.get('extraction_method', 'unknown'),
            total_questions=len(questions),
            total_marks=sum(q.marks or 0 for q in questions if q.marks),
            is_processed=True,
            processing_status='completed'
        )
        await crud.create_async(new_paper)

        for q in questions:
            new_question = Question(
                question_id=q.id,
                paper_id=paper_id,
                question_number=q.question_number,
                full_question_number=q.full_question_number,
                text=q.text,
                clean_text=q.clean_text,
                marks=q.marks,
                section=q.section,
                topic=q.topic,
                difficulty=q.difficulty,
                difficulty_score=q.difficulty_confidence,
                topic_confidence=q.topic_confidence,
                keywords=q.keywords,
                year=year,
                sub_questions=json.dumps(q.sub_questions) if q.sub_questions else None
            )
            await crud.create_async(new_question)
        
        return {
            "message": "Paper uploaded and processed successfully",
            "paper_id": paper_id,
            "questions_found": len(questions)
        }

    except HTTPException:
        # Re-raise HTTP exceptions directly
        raise
    except Exception as e:
        logger.error(f"Failed to process uploaded paper '{file.filename}': {e}", exc_info=True)
        # Clean up the created file on failure
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

@router.get("/{paper_id}")
async def get_paper(paper_id: str, db: AsyncSession = Depends(get_async_db)):
    """Get paper by ID"""
    crud = CRUDOperations(db)
    paper = await crud.get_by_field_async(QuestionPaper, 'paper_id', paper_id)
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    # Get questions for this paper
    questions = await crud.get_all_async(Question, filters={'paper_id': paper_id})
    
    # Assuming you have Pydantic schemas for responses
    # return PaperResponse.from_orm(paper, {"questions": questions})
    return {"paper": paper.__dict__, "questions": [q.__dict__ for q in questions]}

@router.delete("/{paper_id}")
async def delete_paper(paper_id: str, db: AsyncSession = Depends(get_async_db)):
    """Delete paper and associated questions"""
    crud = CRUDOperations(db)
    paper = await crud.get_by_field_async(QuestionPaper, 'paper_id', paper_id)
    
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    
    # Delete associated questions first
    await crud.delete_by_filters_async(Question, filters={'paper_id': paper_id})
    
    # Delete the paper record
    await crud.delete_async(paper)
    
    # Optional: Delete the physical file
    if paper.file_path and PathLib(paper.file_path).exists():
        try:
            PathLib(paper.file_path).unlink()
            logger.info(f"Deleted physical file: {paper.file_path}")
        except Exception as e:
            logger.warning(f"Could not delete file {paper.file_path}: {e}")
    
    return {"message": f"Paper '{paper_id}' and its questions were deleted successfully"}

@router.post("/{paper_id}/reprocess")
async def reprocess_paper(paper_id: str, db: AsyncSession = Depends(get_async_db)):
    """Reprocess a paper (re-extract, re-parse, re-classify)"""
    # This is a complex operation. A full implementation would involve finding the
    # original file, re-running the processing pipeline, and updating the database.
    # This is a placeholder for that logic.
    crud = CRUDOperations(db)
    paper = await crud.get_by_field_async(QuestionPaper, 'paper_id', paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper to reprocess not found.")
    
    logger.info(f"Reprocessing for paper '{paper_id}' has been triggered.")
    # TODO: Implement the full reprocessing logic, similar to the upload endpoint.
    # It should delete old questions before adding new ones.
    return {"message": "Reprocessing triggered. This feature is not fully implemented yet."}

@router.get("/")
async def get_all_question_papers(
    db: AsyncSession = Depends(get_async_db),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0)
):
    """Endpoint to retrieve all question papers."""
    crud = CRUDOperations(db)
    papers = await crud.get_all_async(QuestionPaper, limit=limit, offset=offset)
    return papers