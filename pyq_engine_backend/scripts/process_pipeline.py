#!/usr/bin/env python3
"""
Complete pipeline for processing PDFs from start to finish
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

def process_pipeline():
    """Complete processing pipeline"""
    logger.info("=" * 60)
    logger.info("PYQ Engine - Complete Processing Pipeline")
    logger.info("=" * 60)
    
    # Initialize database
    init_database()
    
    # Initialize components
    pdf_extractor = PDFExtractor()
    question_parser = QuestionParser()
    
    # Statistics
    stats = {
        'pdfs_processed': 0,
        'text_extracted': 0,
        'questions_parsed': 0,
        'questions_saved': 0
    }
    
    # Process all PDFs
    logger.info("Processing PDFs...")
    
    for pdf_file in settings.RAW_PDFS_DIR.rglob("*.pdf"):
        try:
            logger.info(f"Processing: {pdf_file.relative_to(settings.RAW_PDFS_DIR)}")
            
            # Extract text
            text, metadata = pdf_extractor.extract_from_pdf(pdf_file)
            stats['pdfs_processed'] += 1
            
            if not text:
                logger.warning(f"  No text extracted from {pdf_file.name}")
                continue
            
            stats['text_extracted'] += 1
            
            # Save extracted text
            relative_path = pdf_file.relative_to(settings.RAW_PDFS_DIR)
            text_file = settings.EXTRACTED_TEXT_DIR / relative_path.with_suffix('.txt')
            text_file.parent.mkdir(parents=True, exist_ok=True)
            text_file.write_text(text, encoding='utf-8')
            
            # Parse questions
            questions = question_parser.parse_file(text_file)
            if not questions:
                logger.warning(f"  No questions parsed from {pdf_file.name}")
                continue
            
            stats['questions_parsed'] += len(questions)
            
            # Save parsed questions
            parsed_file = settings.PARSED_QUESTIONS_DIR / relative_path.with_suffix('.json')
            parsed_file.parent.mkdir(parents=True, exist_ok=True)
            question_parser.save_questions(questions, parsed_file)
            
            # Classify and save to database
            subject = metadata.get('subject', 'UNKNOWN')
            topic_classifier = TopicClassifier(subject)
            difficulty_classifier = DifficultyClassifier()
            
            with get_db() as db:
                crud = CRUDOperations(db)
                
                # Create paper record
                paper_id = f"auto_{pdf_file.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                paper = crud.create_paper({
                    'paper_id': paper_id,
                    'title': pdf_file.stem,
                    'branch': metadata.get('branch', 'UNKNOWN'),
                    'semester': metadata.get('semester', 0),
                    'subject': subject,
                    'year': metadata.get('year', datetime.now().year),
                    'exam_type': metadata.get('exam_type', 'unknown'),
                    'file_path': str(pdf_file),
                    'file_size': pdf_file.stat().st_size,
                    'pages': metadata.get('pages', 0),
                    'is_scanned': metadata.get('is_scanned', False),
                    'extraction_method': metadata.get('extraction_method', 'unknown'),
                    'total_questions': len(questions),
                    'total_marks': sum(q.marks or 0 for q in questions if q.marks),
                    'is_processed': True,
                    'processing_status': 'completed',
                    'processed_at': datetime.utcnow()
                })
                
                # Create question records
                for q in questions:
                    # Classify
                    topic, topic_conf = topic_classifier.classify_question(q.text)
                    difficulty, diff_conf = difficulty_classifier.classify(q.text, q.marks)
                    keywords = topic_classifier.extract_keywords(q.text)
                    
                    question = crud.create_question({
                        'question_id': q.id,
                        'paper_id': paper.paper_id,
                        'question_number': q.question_number,
                        'full_question_number': q.full_question_number,
                        'text': q.text,
                        'clean_text': q.clean_text,
                        'marks': q.marks,
                        'section': q.section,
                        'topic': topic,
                        'difficulty': difficulty,
                        'difficulty_score': diff_conf,
                        'topic_confidence': topic_conf,
                        'keywords': keywords,
                        'year': metadata.get('year', datetime.now().year),
                        'sub_questions': json.dumps(q.sub_questions) if q.sub_questions else None,
                        'frequency': 1
                    })
                    
                    stats['questions_saved'] += 1
            
            logger.info(f"  ✓ Processed {len(questions)} questions")
            
        except Exception as e:
            logger.error(f"  ✗ Error processing {pdf_file.name}: {e}")
    
    # Generate report
    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"PDFs processed: {stats['pdfs_processed']}")
    logger.info(f"Text extracted: {stats['text_extracted']}")
    logger.info(f"Questions parsed: {stats['questions_parsed']}")
    logger.info(f"Questions saved to DB: {stats['questions_saved']}")
    
    # Save statistics
    report_file = settings.DATA_DIR / f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_file.write_text(json.dumps(stats, indent=2), encoding='utf-8')
    logger.info(f"Report saved to: {report_file}")

def main():
    parser = argparse.ArgumentParser(description="Complete PDF processing pipeline")
    parser.add_argument("--reset", action="store_true", help="Reset database before processing")
    
    args = parser.parse_args()
    
    if args.reset:
        from app.database.connection import drop_tables
        logger.warning("Resetting database...")
        drop_tables()
    
    process_pipeline()

if __name__ == "__main__":
    main()