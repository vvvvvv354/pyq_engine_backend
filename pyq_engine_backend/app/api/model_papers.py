from fastapi import APIRouter, HTTPException, Depends, Query, Path
from typing import List, Optional
from fastapi.responses import FileResponse
from pathlib import Path as PathLib
from app.database.connection import get_db
from app.database.crud_operations import CRUDOperations
from app.database.models import ModelPaper

router = APIRouter(prefix="/model-papers", tags=["Model Papers"])

@router.get("/")
async def get_model_papers(
    branch: Optional[str] = Query(None),
    semester: Optional[int] = Query(None),
    subject: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0)
):
    """Get list of generated model papers"""
    with get_db() as db:
        crud = CRUDOperations(db)
        
        filters = {}
        if branch:
            filters['branch'] = branch
        if semester:
            filters['semester'] = semester
        if subject:
            filters['subject'] = subject
        
        papers = crud.get_all(ModelPaper, filters=filters, limit=limit, offset=offset)
        total = crud.get_count(ModelPaper, filters=filters)
        
        return {
            "papers": [p.to_dict() for p in papers],
            "total": total,
            "limit": limit,
            "offset": offset
        }

@router.get("/{model_paper_id}")
async def get_model_paper(model_paper_id: str):
    """Get model paper by ID"""
    with get_db() as db:
        crud = CRUDOperations(db)
        paper = crud.get_by_field(ModelPaper, 'model_paper_id', model_paper_id)
        
        if not paper:
            raise HTTPException(404, "Model paper not found")
        
        return paper.to_dict()

@router.get("/{model_paper_id}/pdf")
async def get_model_paper_pdf(model_paper_id: str):
    """Download model paper PDF"""
    pdf_path = f"data/model_papers/{model_paper_id}.pdf"
    
    if not PathLib(pdf_path).exists():
        raise HTTPException(404, "PDF not found")
    
    return FileResponse(
        pdf_path,
        media_type='application/pdf',
        filename=f"{model_paper_id}.pdf"
    )

@router.delete("/{model_paper_id}")
async def delete_model_paper(model_paper_id: str):
    """Delete model paper"""
    with get_db() as db:
        crud = CRUDOperations(db)
        paper = crud.get_by_field(ModelPaper, 'model_paper_id', model_paper_id)
        
        if not paper:
            raise HTTPException(404, "Model paper not found")
        
        # Delete PDF file
        pdf_path = f"data/model_papers/{model_paper_id}.pdf"
        if PathLib(pdf_path).exists():
            PathLib(pdf_path).unlink()
        
        crud.delete(paper)
        
        return {"message": "Model paper deleted successfully"}