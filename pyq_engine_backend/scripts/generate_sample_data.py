#!/usr/bin/env python3
"""
Generate sample data for testing
"""

import json
from pathlib import Path
from datetime import datetime, timedelta
import random
from faker import Faker

# Add project root to path
import sys
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.core.config import settings
from app.core.logger import logger

fake = Faker()

def generate_sample_questions():
    """Generate sample questions for testing"""
    
    subjects = settings.SUBJECTS_AND_TOPICS
    
    difficulty_words = {
        "easy": ["define", "state", "list", "name", "what is", "explain briefly"],
        "medium": ["explain", "describe", "discuss", "compare", "calculate"],
        "hard": ["prove", "derive", "analyze", "evaluate", "design", "optimize"]
    }
    
    questions = []
    
    for year in range(2018, 2024):  # 6 years
        for i, (subject, topics) in enumerate(subjects.items()):
            for topic in topics:
                # Generate 2-5 questions per topic per year
                num_questions = random.randint(2, 5)
                
                for q_num in range(1, num_questions + 1):
                    # Select difficulty
                    difficulty = random.choice(["easy", "medium", "hard"])
                    
                    # Generate question text
                    action = random.choice(difficulty_words[difficulty])
                    question_text = f"{action.capitalize()} {fake.sentence(nb_words=random.randint(5, 10)).lower()}"
                    
                    # Determine marks based on difficulty
                    if difficulty == "easy":
                        marks = random.choice([2, 3, 5])
                    elif difficulty == "medium":
                        marks = random.choice([5, 8, 10])
                    else:  # hard
                        marks = random.choice([10, 12, 15])
                    
                    question = {
                        "id": f"Q_{subject}_{year}_{topic.replace(' ', '_')}_{q_num}",
                        "question_number": f"{q_num}",
                        "text": question_text,
                        "clean_text": question_text,
                        "marks": marks,
                        "difficulty": difficulty,
                        "difficulty_score": random.uniform(0.7, 0.95),
                        "topic": topic,
                        "topic_confidence": random.uniform(0.6, 0.9),
                        "keywords": [topic.lower().split()[0], action, subject.lower()],
                        "section": random.choice(["Section A", "Section B", "Section C"]),
                        "year": year,
                        "branch": "CSM" if "AI" in subject or "Machine Learning" in subject or "Data Science" in subject else "CSE",
                        "semester": 4 if i % 2 == 0 else 5, # Alternate between sem 4 and 5
                        "subject": subject,
                        "paper_id": f"PAPER_{subject}_{year}_{random.randint(1, 3)}",
                        "frequency": random.randint(1, 5),
                        "probability_score": random.uniform(0.1, 0.9),
                        "created_at": datetime(year, random.randint(1, 12), random.randint(1, 28)).isoformat(),
                        "updated_at": datetime(2024, 1, 1).isoformat()
                    }
                    
                    questions.append(question)
    
    return questions

def generate_sample_papers():
    """Generate sample question papers"""
    
    papers = []
    
    branches = ["CSE", "ECE"]
    subjects = {
        "CSE": ["DAA", "OS", "DBMS", "CN", "ML"],
        "ECE": ["DSP", "COMM", "VLSI", "EMT", "CONTROL"]
    }
    
    for year in range(2018, 2024):
        for branch in branches:
            for semester in range(3, 7):
                for subject in subjects.get(branch, []):
                    for exam_type in ["mid_sem", "end_sem"]:
                        paper_id = f"PAPER_{branch}_{semester}_{subject}_{year}_{exam_type}"
                        
                        paper = {
                            "paper_id": paper_id,
                            "title": f"{subject} {year} {exam_type.replace('_', ' ').title()}",
                            "branch": branch,
                            "semester": semester,
                            "subject": subject,
                            "subject_code": subject,
                            "year": year,
                            "exam_type": exam_type,
                            "month": random.choice(["Jan", "Apr", "Jun", "Nov"]),
                            "file_path": f"data/raw_pdfs/{branch}/sem{semester}/{subject}/{year}_{exam_type}.pdf",
                            "file_size": random.randint(1000000, 5000000),
                            "pages": random.randint(5, 20),
                            "is_scanned": random.choice([True, False]),
                            "extraction_method": random.choice(["pdfplumber", "ocr", "pymupdf"]),
                            "total_questions": random.randint(15, 30),
                            "total_marks": random.choice([60, 75, 100]),
                            "duration": random.choice([180, 210, 240]),
                            "is_processed": True,
                            "processing_status": "completed",
                            "processing_error": None,
                            "created_at": datetime(year, random.randint(1, 12), random.randint(1, 28)).isoformat(),
                            "updated_at": datetime(2024, 1, 1).isoformat(),
                            "processed_at": datetime(year, random.randint(1, 12), random.randint(1, 28)).isoformat()
                        }
                        
                        papers.append(paper)
    
    return papers

def generate_sample_predictions():
    """Generate sample predictions"""
    
    predictions = []
    
    for i in range(1, 11):
        prediction_id = f"PRED_CSE_4_DAA_2024_{i}"
        
        prediction = {
            "prediction_id": prediction_id,
            "branch": "CSE",
            "semester": 4,
            "subject": "DAA",
            "exam_type": "end_sem",
            "year": 2024,
            "predicted_questions": [
                {"id": f"Q_DAA_2022_Divide_and_Conquer_1", "probability": 0.85},
                {"id": f"Q_DAA_2021_Greedy_Algorithms_2", "probability": 0.78},
                {"id": f"Q_DAA_2020_Dynamic_Programming_3", "probability": 0.72}
            ],
            "topics_weightage": {
                "Divide and Conquer": 25.5,
                "Greedy Algorithms": 18.2,
                "Dynamic Programming": 22.8
            },
            "marks_distribution": {
                "2_marks": 5,
                "5_marks": 8,
                "10_marks": 4
            },
            "confidence_score": random.uniform(0.6, 0.9),
            "accuracy_score": None,
            "model_version": "1.0",
            "features_used": ["frequency", "recency", "difficulty", "marks"],
            "created_at": datetime(2024, 1, i).isoformat(),
            "expires_at": datetime(2024, 2, i).isoformat()
        }
        
        predictions.append(prediction)
    
    return predictions

def main():
    """Generate all sample data"""
    logger.info("Generating sample data...")
    
    # Create directories
    sample_dir = settings.DATA_DIR / "sample_data"
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate data
    questions = generate_sample_questions()
    papers = generate_sample_papers()
    predictions = generate_sample_predictions()
    
    # Save to files
    questions_file = sample_dir / "sample_questions.json"
    with open(questions_file, 'w', encoding='utf-8') as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)
    
    papers_file = sample_dir / "sample_papers.json"
    with open(papers_file, 'w', encoding='utf-8') as f:
        json.dump(papers, f, indent=2, ensure_ascii=False)
    
    predictions_file = sample_dir / "sample_predictions.json"
    with open(predictions_file, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    
    # Generate sample PDF text files (for parsing testing)
    text_dir = sample_dir / "extracted_text"
    text_dir.mkdir(exist_ok=True)
    
    sample_text = """SECTION A
1. What is an algorithm? Explain with example. (5 Marks)
2. Define time complexity and space complexity. (3 Marks)

SECTION B
3. Explain Divide and Conquer approach with suitable example. (10 Marks)
4. Write algorithm for Merge Sort and analyze its time complexity. (12 Marks)

SECTION C
5. Compare Greedy method and Dynamic Programming. (8 Marks)
6. Solve the knapsack problem using Dynamic Programming. (15 Marks)"""
    
    text_file = text_dir / "sample_daa_2023_endsem.txt"
    text_file.write_text(sample_text, encoding='utf-8')
    
    logger.info(f"✓ Generated {len(questions)} sample questions")
    logger.info(f"✓ Generated {len(papers)} sample papers")
    logger.info(f"✓ Generated {len(predictions)} sample predictions")
    logger.info(f"✓ Sample data saved to: {sample_dir}")
    
    # Create a README
    readme = f"""# Sample Data for PYQ Engine

This directory contains sample data for testing the PYQ Engine.

## Files:
- `sample_questions.json`: {len(questions)} sample questions
- `sample_papers.json`: {len(papers)} sample question papers
- `sample_predictions.json`: {len(predictions)} sample predictions
- `extracted_text/sample_daa_2023_endsem.txt`: Sample extracted text for testing

## Usage:
1. Load the sample data using the API or database import tools
2. Use for testing and demonstration purposes
3. The data covers years 2018-2024 for CSE and ECE branches

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    readme_file = sample_dir / "README.md"
    readme_file.write_text(readme, encoding='utf-8')
    
    logger.info("Sample data generation complete!")

if __name__ == "__main__":
    main()