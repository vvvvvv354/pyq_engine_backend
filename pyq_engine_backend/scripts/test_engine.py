#!/usr/bin/env python3
"""
Test the PYQ Engine functionality
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.config import settings
from app.core.logger import logger
from app.pdf_processing.pdf_extractor import PDFExtractor
from app.parsing.question_parser import QuestionParser
from app.classification.topic_classifier import TopicClassifier
from app.classification.difficulty_classifier import DifficultyClassifier
from app.prediction.probability_calculator import ProbabilityCalculator
from app.prediction.model_paper_generator import ModelPaperGenerator
from app.database.connection import init_database, get_db
from app.database.crud_operations import CRUDOperations

def test_pdf_extraction():
    """Test PDF text extraction"""
    logger.info("Testing PDF extraction...")
    
    # Find a test PDF
    pdf_files = list(settings.RAW_PDFS_DIR.rglob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found for testing")
        return False
    
    test_pdf = pdf_files[0]
    logger.info(f"Testing with: {test_pdf.name}")
    
    extractor = PDFExtractor()
    text, metadata = extractor.extract_from_pdf(test_pdf)
    
    if text and len(text) > 100:
        logger.info(f"✓ PDF extraction successful ({len(text)} chars)")
        return True
    else:
        logger.error("✗ PDF extraction failed")
        return False

def test_question_parsing():
    """Test question parsing"""
    logger.info("Testing question parsing...")
    
    # Create test text
    test_text = """
    SECTION A
    1. What is an algorithm? Explain with example. (5 Marks)
    2. Define time complexity and space complexity. (3 Marks)
    
    SECTION B
    3. Explain Divide and Conquer approach with suitable example. (10 Marks)
    """
    
    parser = QuestionParser()
    questions = parser.parse_text(test_text, {'subject': 'DAA'})
    
    if questions and len(questions) >= 3:
        logger.info(f"✓ Question parsing successful ({len(questions)} questions)")
        for q in questions[:2]:
            logger.info(f"  - Q{q.question_number}: {q.marks} marks")
        return True
    else:
        logger.error("✗ Question parsing failed")
        return False

def test_classification():
    """Test topic and difficulty classification"""
    logger.info("Testing classification...")
    
    test_question = "Explain the Merge Sort algorithm with example and analyze its time complexity."
    
    topic_classifier = TopicClassifier('DAA')
    difficulty_classifier = DifficultyClassifier()
    
    # Test topic classification
    topic, topic_conf = topic_classifier.classify_question(test_question)
    logger.info(f"Topic: {topic} (confidence: {topic_conf:.2f})")
    
    # Test difficulty classification
    difficulty, diff_conf = difficulty_classifier.classify(test_question, marks=10)
    logger.info(f"Difficulty: {difficulty} (confidence: {diff_conf:.2f})")
    
    if topic and difficulty:
        logger.info("✓ Classification successful")
        return True
    else:
        logger.error("✗ Classification failed")
        return False

def test_prediction():
    """Test prediction system"""
    logger.info("Testing prediction system...")
    
    # Create test questions
    test_questions = [
        {
            'id': 'test1',
            'text': 'Explain algorithm analysis',
            'marks': 5,
            'difficulty': 'easy',
            'topic': 'Algorithm Analysis',
            'year': 2020,
            'frequency': 3
        },
        {
            'id': 'test2',
            'text': 'Prove time complexity of Merge Sort',
            'marks': 10,
            'difficulty': 'hard',
            'topic': 'Divide and Conquer',
            'year': 2021,
            'frequency': 2
        },
        {
            'id': 'test3',
            'text': 'Define algorithm properties',
            'marks': 2,
            'difficulty': 'easy',
            'topic': 'Basics',
            'year': 2022,
            'frequency': 5
        }
    ]
    
    calculator = ProbabilityCalculator()
    predicted = calculator.predict_top_questions(test_questions, current_year=2024, top_n=2)
    
    if predicted and len(predicted) > 0:
        logger.info("✓ Prediction successful")
        for q in predicted:
            logger.info(f"  - {q.get('topic')}: {q.get('probability_score'):.2f}")
        return True
    else:
        logger.error("✗ Prediction failed")
        return False

def test_database():
    """Test database operations"""
    logger.info("Testing database...")
    
    try:
        init_database()
        
        with get_db() as db:
            crud = CRUDOperations(db)
            stats = crud.get_database_stats()
            
            logger.info(f"Database stats: {stats}")
            logger.info("✓ Database test successful")
            return True
            
    except Exception as e:
        logger.error(f"✗ Database test failed: {e}")
        return False

def test_api():
    """Test API endpoints"""
    logger.info("Testing API...")
    
    # This would test actual API calls
    # For now, just check if components are importable
    try:
        from app.main import app
        from app.api.routes import router
        
        logger.info("✓ API components import successful")
        return True
    except Exception as e:
        logger.error(f"✗ API test failed: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    logger.info("=" * 60)
    logger.info("RUNNING ALL TESTS")
    logger.info("=" * 60)
    
    tests = [
        ("PDF Extraction", test_pdf_extraction),
        ("Question Parsing", test_question_parsing),
        ("Classification", test_classification),
        ("Prediction", test_prediction),
        ("Database", test_database),
        ("API", test_api)
    ]
    
    results = []
    for test_name, test_func in tests:
        logger.info(f"\n{test_name}:")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            logger.error(f"Test error: {e}")
            results.append((test_name, False))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("TEST SUMMARY")
    logger.info("=" * 60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        logger.info(f"{test_name:20} {status}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed!")
        return True
    else:
        logger.warning("⚠️  Some tests failed")
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)