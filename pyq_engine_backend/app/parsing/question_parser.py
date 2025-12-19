import re
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
from datetime import datetime

from app.core.config import settings
from app.core.logger import logger
from app.pdf_processing.text_cleaner import TextCleaner

@dataclass
class Question:
    """Question data class"""
    id: str
    question_number: str
    full_question_number: str
    text: str
    clean_text: str
    marks: Optional[int]
    section: str
    sub_questions: List[Dict]
    parent_id: Optional[str]
    level: int
    metadata: Dict[str, Any]
    
    def to_dict(self):
        return asdict(self)
    
    def to_json(self):
        return json.dumps(asdict(self), default=str, ensure_ascii=False)

class QuestionParser:
    """
    Advanced question parser for extracting structured questions from text
    """
    
    def __init__(self):
        self.text_cleaner = TextCleaner()
        
        # Question patterns (ordered by priority)
        self.question_patterns = [
            # Q1, Q.1, Question 1
            (r'(Q\.?\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*)\s*(.*?)(?=Q\.?\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|Question\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|\d+[a-z]*(?:\([a-zA-Z0-9]+\))*[\.\)]|\([a-zA-Z0-9]+\)|SECTION|PART|$)', re.DOTALL | re.IGNORECASE),
            
            # Question 1, Question 2(a)
            (r'(Question\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*)\s*(.*?)(?=Question\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|Q\.?\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|\d+[a-z]*(?:\([a-zA-Z0-9]+\))*[\.\)]|\([a-zA-Z0-9]+\)|SECTION|PART|$)', re.DOTALL | re.IGNORECASE),
            
            # 1., 1), 2(a)., 2(a))
            (r'(\d+[a-z]*(?:\([a-zA-Z0-9]+\))*[\.\)])\s*(.*?)(?=\d+[a-z]*(?:\([a-zA-Z0-9]+\))*[\.\)]|Q\.?\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|Question\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|\([a-zA-Z0-9]+\)|SECTION|PART|$)', re.DOTALL),
            
            # (a), (b), (i), (ii)
            (r'(\([a-zA-Z0-9]+\))\s*(.*?)(?=\([a-zA-Z0-9]+\)|\d+[a-z]*(?:\([a-zA-Z0-9]+\))*[\.\)]|Q\.?\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|Question\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|SECTION|PART|$)', re.DOTALL),
        ]
        
        # Marks patterns
        self.marks_patterns = [
            r'\((\d+)\s*[Mm]arks?\)',
            r'\[(\d+)\s*[Mm]arks?\]',
            r'Marks?\s*[:\-]?\s*(\d+)',
            r'\((\d+)\)\s*[Mm]arks?',
            r'(\d+)\s*[Mm]arks?',
            r'\((\d+)\s*M\)',
            r'\[(\d+)\s*M\]',
        ]
        
        # Section patterns
        self.section_patterns = [
            (r'(SECTION\s*[A-Z])\s*(.*?)(?=SECTION\s*[A-Z]|PART\s*[A-Z]|$)', re.IGNORECASE),
            (r'(PART\s*[A-Z])\s*(.*?)(?=PART\s*[A-Z]|SECTION\s*[A-Z]|$)', re.IGNORECASE),
            (r'([A-Z]\s*SECTION)\s*(.*?)(?=[A-Z]\s*SECTION|$)', re.IGNORECASE),
        ]
    
    def parse_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Question]:
        """
        Parse text into structured questions
        
        Args:
            text: Raw text to parse
            metadata: Additional metadata about the paper
            
        Returns:
            List of parsed Question objects
        """
        if metadata is None:
            metadata = {}
        
        # Clean text first
        cleaned_text = self.text_cleaner.clean_text(text)
        
        # Extract sections
        sections = self._extract_sections(cleaned_text)
        
        all_questions = []
        question_counter = 0
        
        for section_name, section_text in sections:
            # Extract questions from this section
            section_questions = self._extract_questions_from_section(
                section_text, 
                section_name,
                metadata
            )
            
            # Assign IDs and update counters
            for i, q in enumerate(section_questions):
                q.id = self._generate_question_id(
                    metadata.get('paper_id', 'unknown'),
                    section_name,
                    q.question_number,
                    question_counter
                )
                question_counter += 1
            
            all_questions.extend(section_questions)
        
        # Build hierarchy for sub-questions
        all_questions = self._build_question_hierarchy(all_questions)
        
        logger.info(f"Parsed {len(all_questions)} questions from text")
        return all_questions
    
    def _extract_sections(self, text: str) -> List[Tuple[str, str]]:
        """Extract sections from text"""
        sections = []
        current_pos = 0
        
        # Try each section pattern
        for pattern, flags in self.section_patterns:
            matches = list(re.finditer(pattern, text, flags | re.DOTALL))
            
            if matches:
                for i, match in enumerate(matches):
                    section_name = match.group(1).strip()
                    
                    # Determine section boundaries
                    start_idx = match.start()
                    end_idx = match.end() if i == len(matches) - 1 else matches[i + 1].start()
                    
                    # Extract section text
                    section_text = text[start_idx:end_idx].strip()
                    
                    sections.append((section_name, section_text))
                    current_pos = end_idx
                
                break  # Use first pattern that matches
        
        # If no sections found, treat entire text as one section
        if not sections:
            sections.append(("Full Paper", text))
        
        return sections
    
    def _extract_questions_from_section(
        self, 
        section_text: str, 
        section_name: str,
        metadata: Dict[str, Any]
    ) -> List[Question]:
        """Extract questions from section text"""
        questions = []
        
        # Try each question pattern
        for pattern, flags in self.question_patterns:
            matches = list(re.finditer(pattern, section_text, flags))
            
            if matches:
                for match in matches:
                    q_num_raw = match.group(1).strip()
                    q_text_raw = match.group(2).strip()
                    
                    # Extract marks
                    marks = self._extract_marks(q_text_raw)
                    
                    # Clean question text (remove marks annotation)
                    clean_text = self._clean_question_text(q_text_raw)
                    
                    # Generate clean question number
                    q_num_clean = self._clean_question_number(q_num_raw)
                    
                    # Create question object
                    question = Question(
                        id="",  # Will be assigned later
                        question_number=q_num_clean,
                        full_question_number=q_num_raw,
                        text=q_text_raw,
                        clean_text=clean_text,
                        marks=marks,
                        section=section_name,
                        sub_questions=[],
                        parent_id=None,
                        level=0,
                        metadata={
                            **metadata,
                            'section': section_name,
                            'raw_question_number': q_num_raw,
                            'extraction_timestamp': datetime.now().isoformat()
                        }
                    )
                    
                    # Extract sub-questions if present
                    sub_questions = self._extract_sub_questions(q_text_raw)
                    if sub_questions:
                        question.sub_questions = sub_questions
                    
                    questions.append(question)
                
                break  # Use first pattern that matches
        
        return questions
    
    def _extract_marks(self, text: str) -> Optional[int]:
        """Extract marks from text"""
        for pattern in self.marks_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except (ValueError, IndexError):
                    continue
        
        # Try to find marks at the end
        lines = text.strip().split('\n')
        for line in reversed(lines[:3]):  # Check last 3 lines
            for pattern in self.marks_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    try:
                        return int(match.group(1))
                    except (ValueError, IndexError):
                        continue
        
        return None
    
    def _clean_question_text(self, text: str) -> str:
        """Clean question text by removing marks annotation"""
        clean_text = text
        
        # Remove marks patterns
        for pattern in self.marks_patterns:
            clean_text = re.sub(pattern, '', clean_text, flags=re.IGNORECASE)
        
        # Remove common artifacts
        artifacts = [
            r'^\s*[\-\*]\s*',
            r'\s+',
            r'Page\s*\d+',
            r'\.{3,}',
        ]
        
        for pattern in artifacts:
            clean_text = re.sub(pattern, ' ', clean_text)
        
        # Trim and normalize
        clean_text = ' '.join(clean_text.split())
        return clean_text.strip()
    
    def _clean_question_number(self, q_num: str) -> str:
        """Clean and normalize question number"""
        # Remove Q, Question, etc.
        clean_num = re.sub(r'^Q(?:\.|\s*|uestion\s*)?', '', q_num, flags=re.IGNORECASE)
        
        # Remove trailing punctuation
        clean_num = re.sub(r'[\.\)]$', '', clean_num)
        
        # Normalize parentheses
        clean_num = re.sub(r'\(', '(', clean_num)
        clean_num = re.sub(r'\)', ')', clean_num)
        
        return clean_num.strip()
    
    def _extract_sub_questions(self, text: str) -> List[Dict[str, Any]]:
        """Extract sub-questions from question text"""
        sub_questions = []
        
        # Pattern for sub-questions: (a), (b), (i), (ii), etc.
        sub_pattern = r'(\([a-zA-Z0-9]+\))\s*(.*?)(?=\([a-zA-Z0-9]+\)|\d+[a-z]*(?:\([a-zA-Z0-9]+\))*[\.\)]|Q\.?\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|Question\s*\d+[a-z]*(?:\([a-zA-Z0-9]+\))*|$)'
        
        matches = list(re.finditer(sub_pattern, text, re.DOTALL))
        
        for i, match in enumerate(matches):
            part = match.group(1).strip('()')
            sub_text = match.group(2).strip()
            
            # Extract marks for sub-question
            sub_marks = self._extract_marks(sub_text)
            
            # Clean sub-question text
            clean_sub_text = self._clean_question_text(sub_text)
            
            sub_questions.append({
                'part': part,
                'text': sub_text,
                'clean_text': clean_sub_text,
                'marks': sub_marks,
                'level': 1
            })
        
        return sub_questions
    
    def _build_question_hierarchy(self, questions: List[Question]) -> List[Question]:
        """Build hierarchical structure for questions with sub-questions"""
        # Group questions by main question number
        question_map = {}
        
        for q in questions:
            # Extract base question number (before any parentheses)
            base_num = re.split(r'[\(\)]', q.question_number)[0]
            
            if base_num not in question_map:
                question_map[base_num] = []
            
            question_map[base_num].append(q)
        
        # Build hierarchy
        hierarchical_questions = []
        
        for base_num, q_list in question_map.items():
            if len(q_list) == 1:
                # Single question, no sub-questions
                hierarchical_questions.append(q_list[0])
            else:
                # Find main question (the one without parentheses or with smallest number)
                main_q = None
                sub_questions = []
                
                for q in q_list:
                    if '(' in q.question_number or ')' in q.question_number:
                        # This is a sub-question
                        sub_questions.append(q)
                    else:
                        # This is the main question
                        if main_q is None or len(q.question_number) < len(main_q.question_number):
                            main_q = q
                
                if main_q:
                    # Add sub-questions to main question
                    for sub_q in sub_questions:
                        sub_q.parent_id = main_q.id
                        sub_q.level = 1
                        main_q.sub_questions.append({
                            'id': sub_q.id,
                            'part': sub_q.question_number,
                            'text': sub_q.text,
                            'marks': sub_q.marks
                        })
                    
                    hierarchical_questions.append(main_q)
        
        return hierarchical_questions
    
    def _generate_question_id(
        self, 
        paper_id: str, 
        section: str, 
        question_num: str, 
        counter: int
    ) -> str:
        """Generate unique question ID"""
        # Create a hash from paper_id + section + question_num
        id_string = f"{paper_id}_{section}_{question_num}_{counter}"
        hash_obj = hashlib.md5(id_string.encode())
        return f"Q_{hash_obj.hexdigest()[:12]}"
    
    def parse_file(self, file_path: Path, metadata: Dict[str, Any] = None) -> List[Question]:
        """Parse questions from a file"""
        try:
            text = file_path.read_text(encoding='utf-8')
            
            if metadata is None:
                metadata = self._extract_metadata_from_filename(file_path)
            
            questions = self.parse_text(text, metadata)
            
            logger.info(f"Parsed {len(questions)} questions from {file_path.name}")
            return questions
            
        except Exception as e:
            logger.error(f"Failed to parse file {file_path}: {e}")
            return []
    
    def _extract_metadata_from_filename(self, file_path: Path) -> Dict[str, Any]:
        """Extract metadata from filename"""
        filename = file_path.name.lower()
        
        metadata = {
            'source_file': str(file_path),
            'filename': file_path.name,
        }
        
        # Extract year
        year_match = re.search(r'20\d{2}', filename)
        if year_match:
            metadata['year'] = int(year_match.group())
        
        # Extract semester
        sem_match = re.search(r'sem[_\s]*(\d+)', filename)
        if sem_match:
            metadata['semester'] = int(sem_match.group(1))
        else:
            # Try Roman numerals
            roman_match = re.search(r'[iI]+', filename)
            if roman_match:
                roman = roman_match.group()
                sem_map = {'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5, 'vi': 6, 'vii': 7, 'viii': 8}
                if roman.lower() in sem_map:
                    metadata['semester'] = sem_map[roman.lower()]
        
        # Extract branch
        for branch in ['cse', 'ece', 'eee', 'mech', 'civil']:
            if branch in filename:
                metadata['branch'] = branch.upper()
                break
        
        # Extract subject (simplified)
        subject_keywords = {
            'daa': 'DAA', 'os': 'OS', 'dbms': 'DBMS', 'cn': 'CN',
            'se': 'SE', 'ml': 'ML', 'ai': 'AI', 'dsp': 'DSP',
            'comm': 'COMM', 'vlsi': 'VLSI', 'emt': 'EMT'
        }
        
        for keyword, subject in subject_keywords.items():
            if keyword in filename:
                metadata['subject'] = subject
                break
        
        # Extract exam type
        if 'mid' in filename:
            metadata['exam_type'] = 'mid_sem'
        elif 'end' in filename:
            metadata['exam_type'] = 'end_sem'
        elif 'supp' in filename:
            metadata['exam_type'] = 'supplementary'
        
        return metadata
    
    def save_questions(self, questions: List[Question], output_path: Path):
        """Save parsed questions to JSON file"""
        try:
            # Convert questions to dictionaries
            questions_data = [q.to_dict() for q in questions]
            
            # Prepare output data
            output_data = {
                'metadata': {
                    'total_questions': len(questions),
                    'total_marks': sum(q.marks or 0 for q in questions),
                    'parsing_timestamp': datetime.now().isoformat(),
                    'parser_version': '1.0.0'
                },
                'questions': questions_data
            }
            
            # Save to file
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, indent=4, ensure_ascii=False, default=str)
            
            logger.info(f"Saved {len(questions)} questions to {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save questions: {e}")
    
    def batch_parse(self, input_dir: Path, output_dir: Path) -> Dict[str, Any]:
        """Parse questions from multiple files"""
        results = {
            'total_files': 0,
            'successful': 0,
            'failed': 0,
            'total_questions': 0,
            'details': []
        }
        
        # Find all text files
        text_files = list(input_dir.rglob('*.txt'))
        results['total_files'] = len(text_files)
        
        for text_file in text_files:
            try:
                # Parse questions
                questions = self.parse_file(text_file)
                
                if questions:
                    # Save parsed questions
                    relative_path = text_file.relative_to(input_dir)
                    output_path = output_dir / relative_path.with_suffix('.json')
                    
                    self.save_questions(questions, output_path)
                    
                    results['successful'] += 1
                    results['total_questions'] += len(questions)
                    
                    logger.info(f"✓ Parsed {len(questions)} questions from {text_file.name}")
                    
                else:
                    results['failed'] += 1
                    logger.warning(f"✗ No questions found in {text_file.name}")
                
                results['details'].append({
                    'file': str(text_file),
                    'questions': len(questions),
                    'success': len(questions) > 0
                })
                
            except Exception as e:
                results['failed'] += 1
                logger.error(f"✗ Failed to parse {text_file.name}: {e}")
        
        return results