import random
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.platypus import PageBreak

from app.core.config import settings
from app.core.logger import logger

class ModelPaperGenerator:
    """
    Generate model question papers based on predictions and patterns
    """
    
    def __init__(self):
        self.exam_pattern = settings.EXAM_PATTERNS
        
    def generate_paper(
        self,
        predicted_questions: List[Dict[str, Any]],
        topic_analysis: Dict[str, Any],
        paper_title: str,
        branch: str,
        semester: int,
        subject: str,
        total_marks: int = 100,
        duration: int = 180
    ) -> Dict[str, Any]:
        """
        Generate a model question paper
        
        Args:
            predicted_questions: List of predicted questions with probabilities
            topic_analysis: Analysis of topic weightage
            paper_title: Title of the model paper
            branch: Branch (CSE, ECE, etc.)
            semester: Semester
            subject: Subject
            total_marks: Total marks for the paper
            duration: Duration in minutes
            
        Returns:
            Dictionary containing the model paper
        """
        try:
            # Get exam pattern for the subject
            pattern = self.exam_pattern
            
            # Sort predicted questions by probability (descending)
            sorted_questions = sorted(
                predicted_questions,
                key=lambda x: x.get('probability_score', 0),
                reverse=True
            )
            
            # Group questions by marks
            questions_by_marks = self._group_questions_by_marks(sorted_questions)
            
            # Generate sections based on pattern
            sections = self._generate_sections(
                questions_by_marks, 
                pattern['marks_distribution'],
                total_marks
            )
            
            # Calculate statistics
            stats = self._calculate_paper_statistics(sections, topic_analysis)
            
            # Create model paper
            model_paper = {
                'metadata': {
                    'title': paper_title,
                    'branch': branch,
                    'semester': semester,
                    'subject': subject,
                    'total_marks': total_marks,
                    'duration': duration,
                    'generation_date': datetime.now().isoformat(),
                    'pattern_used': pattern
                },
                'sections': sections,
                'statistics': stats,
                'instructions': self._generate_instructions(),
                'questions': self._flatten_sections(sections)
            }
            
            logger.info(f"Generated model paper for {subject}")
            return model_paper
            
        except Exception as e:
            logger.error(f"Failed to generate model paper: {e}")
            return {}
    
    def _group_questions_by_marks(self, questions: List[Dict]) -> Dict[int, List[Dict]]:
        """Group questions by marks"""
        groups = {}
        
        for question in questions:
            marks = question.get('marks', 0)
            if marks not in groups:
                groups[marks] = []
            groups[marks].append(question)
        
        return groups
    
    def _generate_sections(
        self, 
        questions_by_marks: Dict[int, List[Dict]],
        section_pattern: Dict[str, Any],
        total_marks: int
    ) -> List[Dict[str, Any]]:
        """Generate paper sections"""
        sections = []
        marks_allocated = 0
        
        for section_name, section_info in section_pattern.items():
            marks_per_question = section_info['marks_per_question']
            num_questions = section_info['total_questions']
            section_marks = marks_per_question * num_questions
            
            # Check if we have enough marks left
            if marks_allocated + section_marks > total_marks:
                num_questions = (total_marks - marks_allocated) // marks_per_question
                section_marks = marks_per_question * num_questions
            
            # Get questions for this marks category
            available_questions = questions_by_marks.get(marks_per_question, [])
            
            # Select questions for this section
            section_questions = self._select_questions_for_section(
                available_questions, 
                num_questions, 
                section_info.get('type', 'mixed')
            )
            
            # Create section
            section = {
                'name': section_name.replace('_', ' ').title(),
                'type': section_info['type'],
                'marks_per_question': marks_per_question,
                'total_questions': len(section_questions),
                'total_marks': section_marks,
                'instructions': self._generate_section_instructions(section_info),
                'questions': section_questions
            }
            
            sections.append(section)
            marks_allocated += section_marks
            
            if marks_allocated >= total_marks:
                break
        
        return sections
    
    def _select_questions_for_section(
        self, 
        questions: List[Dict], 
        num_required: int,
        section_type: str
    ) -> List[Dict]:
        """Select questions for a section"""
        if len(questions) <= num_required:
            return questions
        
        # Different selection strategies based on section type
        if section_type == 'mixed':
            # Mix of difficulties
            return self._select_mixed_questions(questions, num_required)
        elif section_type == 'difficulty_focused':
            # Focus on one difficulty (e.g., all easy for Section A)
            return self._select_by_difficulty(questions, num_required, 'easy')
        else:
            # Random selection
            return random.sample(questions, num_required)
    
    def _select_mixed_questions(self, questions: List[Dict], num_required: int) -> List[Dict]:
        """Select a mix of questions by difficulty"""
        # Group by difficulty
        by_difficulty = {'easy': [], 'medium': [], 'hard': []}
        for q in questions:
            diff = q.get('difficulty', 'medium')
            by_difficulty.get(diff, []).append(q)
        
        # Calculate distribution (40% easy, 40% medium, 20% hard)
        easy_count = int(num_required * 0.4)
        medium_count = int(num_required * 0.4)
        hard_count = num_required - easy_count - medium_count
        
        selected = []
        
        # Select from each category
        selected.extend(by_difficulty['easy'][:easy_count])
        selected.extend(by_difficulty['medium'][:medium_count])
        selected.extend(by_difficulty['hard'][:hard_count])
        
        # If we don't have enough, fill from other categories
        if len(selected) < num_required:
            remaining = num_required - len(selected)
            all_questions = [q for q in questions if q not in selected]
            selected.extend(all_questions[:remaining])
        
        return selected
    
    def _select_by_difficulty(
        self, 
        questions: List[Dict], 
        num_required: int,
        difficulty: str
    ) -> List[Dict]:
        """Select questions by specific difficulty"""
        filtered = [q for q in questions if q.get('difficulty') == difficulty]
        
        if len(filtered) >= num_required:
            return filtered[:num_required]
        else:
            return filtered
    
    def _calculate_paper_statistics(
        self, 
        sections: List[Dict], 
        topic_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate statistics for the generated paper"""
        all_questions = []
        for section in sections:
            all_questions.extend(section['questions'])
        
        # Topic coverage
        topics = {}
        for question in all_questions:
            topic = question.get('topic', 'Unknown')
            if topic not in topics:
                topics[topic] = 0
            topics[topic] += 1
        
        # Difficulty distribution
        difficulties = {'easy': 0, 'medium': 0, 'hard': 0}
        for question in all_questions:
            diff = question.get('difficulty', 'medium')
            if diff in difficulties:
                difficulties[diff] += 1
        
        # Marks distribution
        marks_dist = {}
        for question in all_questions:
            marks = question.get('marks', 0)
            if marks not in marks_dist:
                marks_dist[marks] = 0
            marks_dist[marks] += 1
        
        return {
            'total_questions': len(all_questions),
            'topic_coverage': topics,
            'difficulty_distribution': difficulties,
            'marks_distribution': marks_dist,
            'topic_weightage_match': self._calculate_topic_match(topics, topic_analysis)
        }
    
    def _calculate_topic_match(self, paper_topics: Dict, analysis: Dict) -> float:
        """Calculate how well paper topics match historical weightage"""
        if not analysis:
            return 0.0
        
        total_weight = 0
        matched_weight = 0
        
        for topic, weight in analysis.items():
            if topic in paper_topics:
                matched_weight += weight.get('weightage_percentage', 0)
            total_weight += weight.get('weightage_percentage', 0)
        
        if total_weight > 0:
            return (matched_weight / total_weight) * 100
        return 0.0
    
    def _generate_instructions(self) -> List[str]:
        """Generate general instructions for the paper"""
        return [
            "Answer all questions",
            "All questions carry equal marks unless specified",
            "Assume suitable data if necessary",
            "Write answers neatly and legibly",
            "Mobile phones and calculators are not allowed"
        ]
    
    def _generate_section_instructions(self, section_info: Dict) -> List[str]:
        """Generate section-specific instructions"""
        instructions = []
        
        if section_info['type'] == 'short':
            instructions.append("Answer in brief")
            instructions.append("Strictly within the word limit")
        elif section_info['type'] == 'long':
            instructions.append("Answer in detail")
            instructions.append("Diagrams and examples are expected")
        elif section_info['type'] == 'medium':
            instructions.append("Answer to the point")
            instructions.append("Provide necessary explanations")
        
        if section_info.get('choice', False):
            instructions.append(f"Answer any {section_info['choice']} out of {section_info['total_questions']}")
        
        return instructions
    
    def _flatten_sections(self, sections: List[Dict]) -> List[Dict]:
        """Flatten sections into a single list of questions with section info"""
        flattened = []
        question_num = 1
        
        for section in sections:
            for question in section['questions']:
                flattened.append({
                    'question_number': question_num,
                    'section': section['name'],
                    'marks': question.get('marks', 0),
                    'text': question.get('text', ''),
                    'topic': question.get('topic', ''),
                    'difficulty': question.get('difficulty', 'medium'),
                    'probability_score': question.get('probability_score', 0)
                })
                question_num += 1
        
        return flattened
    
    def save_paper(self, model_paper: Dict, output_path: str):
        """Save model paper to file"""
        try:
            import json
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(model_paper, f, indent=4, ensure_ascii=False)
            logger.info(f"Saved model paper to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save model paper: {e}")
    
    def generate_paper_pdf(self, model_paper: Dict, output_path: str):
        """Generate PDF version of the model paper"""
        try:
            doc = SimpleDocTemplate(output_path, pagesize=A4)
            styles = getSampleStyleSheet()
            
            # Custom styles
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=18,
                spaceAfter=20,
                alignment=1
            )
            
            section_style = ParagraphStyle(
                'SectionTitle',
                parent=styles['Heading2'],
                fontSize=14,
                spaceBefore=20,
                spaceAfter=10,
                textColor=colors.HexColor('#2C3E50')
            )
            
            question_style = ParagraphStyle(
                'Question',
                parent=styles['Normal'],
                fontSize=11,
                spaceAfter=12,
                leftIndent=20
            )
            
            # Build story
            story = []
            
            # Title
            story.append(Paragraph(model_paper['metadata']['title'], title_style))
            
            # Metadata
            meta_lines = [
                f"<b>Branch:</b> {model_paper['metadata']['branch']}",
                f"<b>Semester:</b> {model_paper['metadata']['semester']}",
                f"<b>Subject:</b> {model_paper['metadata']['subject']}",
                f"<b>Total Marks:</b> {model_paper['metadata']['total_marks']}",
                f"<b>Duration:</b> {model_paper['metadata']['duration']} minutes",
                f"<b>Date:</b> {datetime.now().strftime('%d-%m-%Y')}"
            ]
            
            for line in meta_lines:
                story.append(Paragraph(line, styles['Normal']))
                story.append(Spacer(1, 5))
            
            story.append(Spacer(1, 20))
            
            # Instructions
            story.append(Paragraph("General Instructions:", section_style))
            for instruction in model_paper['instructions']:
                story.append(Paragraph(f"• {instruction}", styles['Normal']))
                story.append(Spacer(1, 5))
            
            story.append(PageBreak())
            
            # Questions
            current_section = None
            question_counter = 1
            
            for question in model_paper['questions']:
                # Section header
                if current_section != question['section']:
                    current_section = question['section']
                    story.append(Paragraph(current_section, section_style))
                    story.append(Spacer(1, 10))
                
                # Question text
                q_text = f"{question_counter}. {question['text']} [{question['marks']} Marks]"
                story.append(Paragraph(q_text, question_style))
                story.append(Spacer(1, 15))
                
                question_counter += 1
            
            # Build PDF
            doc.build(story)
            logger.info(f"Generated PDF at {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to generate PDF: {e}")
            # Fallback to JSON
            self.save_paper(model_paper, output_path.replace('.pdf', '.json'))