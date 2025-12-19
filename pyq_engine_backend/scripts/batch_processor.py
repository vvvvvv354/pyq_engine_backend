#!/usr/bin/env python3
"""
Batch processor for handling multiple PDFs at once
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.config import settings
from app.core.logger import logger
from app.pdf_processing.pdf_extractor import PDFExtractor
from app.parsing.question_parser import QuestionParser
from app.classification.topic_classifier import TopicClassifier
from app.classification.difficulty_classifier import DifficultyClassifier
from app.database.connection import get_db, init_database
from app.database.crud_operations import CRUDOperations
from app.database.models import QuestionPaper, Question

def process_directory(input_dir: Path, metadata: dict = None):
    """Process all PDFs in a directory"""
    
    if metadata is None:
        metadata = {}
    
    # Initialize components
    pdf_extractor = PDFExtractor()
    question_parser = QuestionParser()
    
    # Find all PDFs
    pdf_files = list(input_dir.rglob('*.pdf'))
    
    if not pdf_files:
        logger.warning(f"No PDF files found in {input_dir}")
        return
    
    logger.info(f"Found {len(pdf_files)} PDF files to process")
    
    results = {
        'total': len(pdf_files),
        'successful': 0,
        'failed': 0,
        'details': []
    }
    
    for pdf_path in pdf_files:
        try:
            logger.info(f"Processing: {pdf_path}")
            
            # Extract text
            text, pdf_metadata = pdf_extractor.extract_from_pdf(pdf_path)
            
            if not text:
                logger.warning(f"No text extracted from {pdf_path.name}")
                results['failed'] += 1
                results['details'].append({
                    'file': str(pdf_path),
                    'status': 'failed',
                    'error': 'No text extracted'
                })
                continue
            
            # Parse questions
            questions = question_parser.parse_text(text, {**metadata, **pdf_metadata})
            
            if not questions:
                logger.warning(f"No questions found in {pdf_path.name}")
                results['failed'] += 1
                results['details'].append({
                    'file': str(pdf_path),
                    'status': 'failed',
                    'error': 'No questions found'
                })
                continue
            
            # Classify questions
            subject = metadata.get('subject') or pdf_metadata.get('subject')
            topic_classifier = TopicClassifier(subject)
            difficulty_classifier = DifficultyClassifier()
            
            classified_questions = []
            for question in questions:
                # Classify topic
                topic, confidence = topic_classifier.classify_question(question.text)
                question.topic = topic
                question.topic_confidence = confidence
                
                # Classify difficulty
                difficulty, diff_confidence = difficulty_classifier.classify(question.text, question.marks)
                question.difficulty = difficulty
                question.difficulty_confidence = diff_confidence
                
                classified_questions.append(question)
            
            # Save to database
            with get_db() as db:
                crud = CRUDOperations(db)
                
                # Create paper record
                paper = QuestionPaper(
                    paper_id=f"batch_{pdf_path.stem}_{datetime.now().timestamp()}",
                    title=pdf_path.stem,
                    branch=metadata.get('branch', 'UNKNOWN'),
                    semester=metadata.get('semester', 0),
                    subject=metadata.get('subject', 'UNKNOWN'),
                    year=metadata.get('year', datetime.now().year),
                    exam_type=metadata.get('exam_type', 'unknown'),
                    file_path=str(pdf_path),
                    file_size=pdf_path.stat().st_size,
                    pages=pdf_metadata.get('pages', 0),
                    is_scanned=pdf_metadata.get('is_scanned', False),
                    extraction_method=pdf_metadata.get('extraction_method'),
                    total_questions=len(questions),
                    total_marks=sum(q.marks or 0 for q in questions),
                    is_processed=True,
                    processing_status='completed'
                )
                
                crud.create(paper)
                
                # Create question records
                for q in classified_questions:
                    question = Question(
                        question_id=q.id,
                        paper_id=paper.id,
                        question_number=q.question_number,
                        full_question_number=q.full_question_number,
                        text=q.text,
                        clean_text=q.clean_text,
                        marks=q.marks,
                        section=q.section,
                        topic=q.topic,
                        difficulty=q.difficulty,
                        difficulty_score=q.difficulty_confidence,
                        keywords=[],
                        year=metadata.get('year', datetime.now().year)
                    )
                    crud.create(question)
            
            results['successful'] += 1
            results['details'].append({
                'file': str(pdf_path),
                'status': 'success',
                'questions': len(questions)
            })
            
            logger.info(f"✓ Successfully processed {pdf_path.name} ({len(questions)} questions)")
            
        except Exception as e:
            results['failed'] += 1
            results['details'].append({
                'file': str(pdf_path),
                'status': 'failed',
                'error': str(e)
            })
            logger.error(f"✗ Failed to process {pdf_path.name}: {e}")
    
    # Save results
    results_file = settings.DATA_DIR / f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Batch processing complete. Results: {results_file}")
    logger.info(f"Successful: {results['successful']}/{results['total']}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Batch process PDF question papers")
    parser.add_argument("input_dir", help="Directory containing PDF files")
    parser.add_argument("--branch", help="Branch (CSE, ECE, etc.)")
    parser.add_argument("--semester", type=int, help="Semester")
    parser.add_argument("--subject", help="Subject")
    parser.add_argument("--year", type=int, help="Year")
    parser.add_argument("--exam-type", help="Exam type (mid_sem, end_sem, etc.)")
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Prepare metadata
    metadata = {}
    if args.branch:
        metadata['branch'] = args.branch
    if args.semester:
        metadata['semester'] = args.semester
    if args.subject:
        metadata['subject'] = args.subject
    if args.year:
        metadata['year'] = args.year
    if args.exam_type:
        metadata['exam_type'] = args.exam_type
    
    # Initialize database
    init_database()
    
    # Process directory
    results = process_directory(input_dir, metadata)
    
    if results['successful'] == 0:
        sys.exit(1)

if __name__ == "__main__":
    main()