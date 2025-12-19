import re
import string
from typing import List, Tuple, Optional, Dict
from nltk.tokenize import sent_tokenize, word_tokenize
import nltk

# Download NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

from app.core.logger import logger

class TextCleaner:
    """Advanced text cleaning and normalization"""
    
    def __init__(self, language: str = 'english'):
        self.language = language
        self.common_abbreviations = {
            'e.g.': 'for example',
            'i.e.': 'that is',
            'etc.': 'and so on',
            'vs.': 'versus',
            'viz.': 'namely',
            'cf.': 'compare',
        }
        
        # Common OCR errors mapping
        self.ocr_corrections = {
            # Numbers
            'O': '0', 'I': '1', 'l': '1',
            # Special characters
            '`': "'", '‘': "'", '’': "'", '‚': "'",
            '“': '"', '”': '"', '„': '"',
            '–': '-', '—': '-',
            '…': '...',
        }

        # Compile OCR corrections regex for efficiency
        self.ocr_corrections_regex = re.compile(
            "|".join(map(re.escape, self.ocr_corrections.keys()))
        )
    
    def clean_text(self, text: str, remove_headers: bool = True) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text to clean
            remove_headers: Whether to remove headers/footers
            
        Returns:
            Cleaned text
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Step 1: Basic cleaning
        text = self._basic_cleaning(text)
        
        # Step 2: Fix OCR errors
        text = self._fix_ocr_errors(text)
        
        # Step 3: Remove headers/footers if requested
        if remove_headers:
            text = self._remove_headers_footers(text)
        
        # Step 4: Normalize whitespace
        text = self._normalize_whitespace(text)
        
        # Step 5: Fix sentence boundaries
        text = self._fix_sentence_boundaries(text)
        
        return text.strip()
    
    def _basic_cleaning(self, text: str) -> str:
        """Basic text cleaning"""
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Fix broken words (word- followed by newline)
        text = re.sub(r'(\w+)-\s+\n\s*(\w+)', r'\1\2', text)
        
        # Fix broken sentences
        text = re.sub(r'\.\s+\n\s*([a-z])', r'. \1', text)
        
        return text
    
    def _fix_ocr_errors(self, text: str) -> str:
        """Fix common OCR errors"""
        # Use a single regex pass for efficiency
        text = self.ocr_corrections_regex.sub(lambda m: self.ocr_corrections[m.group(0)], text)
        # Fix spaced-out numbers (e.g., "1 0" -> "10")
        text = re.sub(r'(\d)\s+(\d)', r'\1\2', text)
        
        # Fix spaced-out punctuation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        text = re.sub(r'([.,;:!?])\s+', r'\1 ', text)
        
        return text
    
    def _remove_headers_footers(self, text: str) -> str:
        """Remove headers and footers"""
        lines = text.split('\n')
        cleaned_lines = []
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            # Skip if line matches header/footer patterns
            if self._is_header_footer(line_stripped, i, len(lines)):
                continue
            
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _is_header_footer(self, line: str, line_num: int, total_lines: int) -> bool:
        """
        Check if line is likely a header or footer
        """
        # Skip empty lines
        if not line:
            return False
        
        # Common header/footer patterns
        patterns = [
            r'^\s*\d+\s*$',  # Page number alone
            r'^Page\s+\d+\s+of\s+\d+$',
            r'^-\s*\d+\s*-$',  # - 1 -
            r'^http://',  # URLs
            r'^www\.',  # URLs
            r'^\s*©\s*',  # Copyright
            r'^\s*All rights reserved',  # Copyright text
            r'^Confidential',
            r'^\s*[A-Z\s]{5,50}\s*$',  # All caps short line (5-50 chars)
        ]
        
        for pattern in patterns:
            if re.match(pattern, line, re.IGNORECASE):
                return True
        
        # Check if line is repeated (common in headers)
        if line_num < 3 or line_num > total_lines - 3:  # First/last few lines
            # Lines that are too short and contain special chars
            if len(line) < 50 and any(c in line for c in '©®™•·'):
                return True
        
        return False
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace"""
        # Remove trailing/leading whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        
        # Remove empty lines at beginning and end
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()
        
        # Join with single newline
        return '\n'.join(lines)
    
    def _fix_sentence_boundaries(self, text: str) -> str:
        """Fix sentence boundaries"""
        # Expand common abbreviations to avoid incorrect sentence splits
        for abbr, expansion in self.common_abbreviations.items():
            text = text.replace(abbr, expansion)

        # Split into paragraphs
        paragraphs = text.split('\n\n')
        fixed_paragraphs = []
        
        for para in paragraphs:
            # Re-join lines within a paragraph, but preserve paragraph breaks
            para_cleaned = re.sub(r'\s*\n\s*', ' ', para)
            if len(para_cleaned.split()) > 5:  # Only process real paragraphs
                # Use NLTK for sentence tokenization
                try:
                    sentences = sent_tokenize(para_cleaned, language=self.language)
                    fixed_paragraphs.append(' '.join(s.strip() for s in sentences))
                except Exception as e:
                    logger.warning(f"Sentence tokenization failed: {e}")
                    fixed_paragraphs.append(para_cleaned)
            else:
                fixed_paragraphs.append(para)
        
        return '\n\n'.join(fixed_paragraphs)
    
    def extract_sections(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract sections from text (like Section A, Part B, etc.)
        
        Returns:
            List of (section_name, section_text) tuples
        """
        sections = []
        
        # Common section patterns
        section_patterns = [
            r'(SECTION\s*[A-Z])\s*(.*?)(?=SECTION\s*[A-Z]|$)',
            r'(PART\s*[A-Z])\s*(.*?)(?=PART\s*[A-Z]|$)',
            r'([A-Z]\s*SECTION)\s*(.*?)(?=[A-Z]\s*SECTION|$)',
            r'(Question\s*Paper\s*Code:\s*[A-Z0-9]+)\s*(.*?)(?=Question\s*Paper|$)',
        ]
        
        current_pos = 0
        
        for pattern in section_patterns:
            matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
            
            if matches:
                for i, match in enumerate(matches):
                    section_name = match.group(1).strip()
                    section_text = match.group(2).strip()
                    
                    # Determine start and end
                    start_idx = match.start()
                    end_idx = match.end() if i == len(matches) - 1 else matches[i + 1].start()
                    
                    # Extract full section text
                    full_section_text = text[start_idx:end_idx].strip()
                    
                    sections.append((section_name, full_section_text))
                    current_pos = end_idx
                
                break  # Use first pattern that matches
        
        # If no sections found, treat entire text as one section
        if not sections:
            sections.append(("Full Paper", text))
        
        return sections
    
    def extract_questions(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract questions from text
        
        Returns:
            List of (question_number, question_text) tuples
        """
        questions = []
        
        # Question number patterns
        patterns = [
            r'((?:Question|Q)\.?\s*\d+[a-z]?)\s*(.*?)(?=(?:Question|Q)\.?\s*\d+[a-z]?\b|\Z)',
            # More generic: number followed by a parenthesis or dot
            r'(\d+[a-z]?[\.\)])\s*(.*?)(?=\d+[a-z]?[\.\)]\s|\Z)',
            r'\((\d+[a-z]?)\)\s*(.*?)(?=\(\d+[a-z]?\)\s|\Z)',
        ]
        
        for pattern in patterns:
            matches = list(re.finditer(pattern, text, re.DOTALL | re.IGNORECASE))
            
            if matches:
                for match in matches:
                    q_num = match.group(1).strip()
                    q_text = match.group(2).strip()
                    
                    if q_text:  # Only add if there's text
                        questions.append((q_num, q_text))
                
                break  # Use first pattern that matches
        
        return questions
    
    def extract_marks(self, text: str) -> Optional[int]:
        """
        Extract marks from text
        
        Returns:
            Marks or None if not found
        """
        patterns = [
            r'\((\d+)\s*[Mm]arks?\)',
            r'\[(\d+)\s*[Mm]arks?\]',
            r'Marks?\s*[:\-]?\s*(\d+)',
            r'\((\d+)\)\s*[Mm]arks?',
            r'(\d+)\s*[Mm]arks?',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except (ValueError, IndexError):
                    continue
        
        return None
    
    def analyze_text_quality(self, text: str) -> Dict[str, float]:
        """
        Analyze text quality
        
        Returns:
            Dictionary with quality metrics
        """
        metrics = {
            'length': len(text),
            'word_count': 0,
            'sentence_count': 0,
            'avg_sentence_length': 0,
            'avg_word_length': 0,
            'unique_word_ratio': 0,
            'readability_score': 0,
        }
        
        if not text.strip():
            return metrics
        
        # Word count
        words = [w for w in text.split() if w]
        metrics['word_count'] = len(words)
        
        # Sentence count (approximate)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        metrics['sentence_count'] = len(sentences)
        
        # Average sentence length
        if sentences:
            metrics['avg_sentence_length'] = len(words) / len(sentences)
        
        # Average word length
        if words:
            total_chars = sum(len(word) for word in words)
            metrics['avg_word_length'] = total_chars / len(words)
        
        # Unique word ratio
        if words:
            unique_words = set(word.lower() for word in words)
            metrics['unique_word_ratio'] = len(unique_words) / len(words)
        
        # Simple readability score
        if metrics['avg_sentence_length'] > 0 and metrics['avg_word_length'] > 0:
            # Flesch Reading Ease approximation
            readability = 206.835 - (1.015 * metrics['avg_sentence_length']) - (84.6 * metrics['avg_word_length'])
            metrics['readability_score'] = max(0, min(100, readability))
        
        return metrics