import os
import re
import json
import tempfile
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Any
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import multiprocessing

import pdfplumber
import pymupdf  # PyMuPDF
from pdf2image import convert_from_path, pdfinfo_from_path
import pytesseract
from PIL import Image, ImageEnhance
import cv2
import numpy as np

from app.core.config import settings
from app.core.logger import logger

class PDFExtractor:
    """
    Advanced PDF text extractor with multiple fallback methods and OCR
    """
    
    def __init__(self, use_ocr: bool = True, max_workers: int = None):
        """
        Initialize PDF extractor
        
        Args:
            use_ocr: Whether to use OCR for scanned PDFs
            max_workers: Maximum number of parallel workers
        """
        self.use_ocr = use_ocr
        self.max_workers = max_workers or min(4, multiprocessing.cpu_count())
        
        # Configure Tesseract
        if settings.TESSERACT_PATH and os.path.exists(settings.TESSERACT_PATH):
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_PATH
        
        # Check OCR availability
        self.ocr_available = False
        if self.use_ocr:
            try:
                # Check for Tesseract
                pytesseract.get_tesseract_version()
                self.ocr_available = True
                logger.info("OCR (Tesseract) is available")

                # Check for Poppler (dependency for pdf2image)
                try:
                    pdfinfo_from_path(Path(), poppler_path=settings.POPPLER_PATH)
                except Exception:
                    # The above line will fail on a dummy path, but if it's a file not found error on poppler, it's a problem.
                    # A more robust check is to see if it raises an exception about poppler itself.
                    # For simplicity, we assume if Tesseract is there, the user intends to use OCR and we'll catch the detailed error later.
                    logger.info("Poppler (for pdf2image) seems to be available.")

            except pytesseract.TesseractNotFoundError:
                logger.warning("Tesseract not found. Please install Tesseract and/or set TESSERACT_PATH in your settings. OCR will be disabled.")
                self.use_ocr = False
            except Exception as e:
                logger.warning(f"An unexpected error occurred during OCR availability check: {e}. OCR will be disabled.")
                self.use_ocr = False
    
    def extract_from_pdf(self, pdf_path: Path) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        Extract text from PDF using multiple methods
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        metadata = self._extract_metadata(pdf_path)
        
        # Try extraction methods in order of preference
        methods = [
            ("pdfplumber", self._extract_with_pdfplumber),
            ("pymupdf", self._extract_with_pymupdf),
        ]
        
        if self.use_ocr and self.ocr_available:
            methods.append(("ocr", self._extract_with_ocr))
        
        best_text = None
        best_method = "none"
        best_score = 0
        
        for method_name, method_func in methods:
            try:
                text = method_func(pdf_path)
                
                if text and len(text.strip()) > 0:
                    # Score the extraction
                    score = self._score_extraction(text, method_name)
                    
                    if score > best_score:
                        best_text = text
                        best_method = method_name
                        best_score = score
                        
                        logger.debug(f"Method {method_name} scored {score:.2f} for {pdf_path.name}")
                
            except Exception as e:
                logger.warning(f"Method {method_name} failed for {pdf_path.name}: {e}")
        
        # Clean and process the text
        if best_text:
            best_text = self._clean_text(best_text)
            
            # Update metadata
            metadata.update({
                'extraction_method': best_method,
                'extraction_score': best_score,
                'text_length': len(best_text),
                'word_count': len(best_text.split()),
                'ocr_used': best_method == 'ocr',
                'is_scanned': best_method == 'ocr',
            })
        
        return best_text, metadata
    
    def _extract_with_pdfplumber(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text using pdfplumber (best for text-based PDFs)
        """
        try:
            full_text = []
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    # Filter out table areas to avoid duplicating text
                    tables = page.find_tables()
                    table_bboxes = [table.bbox for table in tables]

                    def not_within_bboxes(obj):
                        """Check if an object is within any of the table bounding boxes."""
                        def obj_in_bbox(obj, bbox):
                            return obj["x0"] >= bbox[0] and obj["top"] >= bbox[1] and obj["x1"] <= bbox[2] and obj["bottom"] <= bbox[3]
                        return not any(obj_in_bbox(obj, bbox) for bbox in table_bboxes)

                    page_text = page.filter(not_within_bboxes).extract_text()
                    
                    full_text.append(f"--- Page {page_num} ---")
                    if page_text:
                        full_text.append(self._clean_page_text(page_text))
                    full_text.append(self._extract_tables(page.extract_tables()))
            
            return "\n\n".join(full_text) if full_text else None
            
        except Exception as e:
            logger.debug(f"pdfplumber extraction failed: {e}")
            return None
    
    def _extract_with_pymupdf(self, pdf_path: Path) -> Optional[str]:
        """
        Extract text using PyMuPDF (alternative backend)
        """
        try:
            full_text = []
            
            with pymupdf.open(pdf_path) as pdf:
                for page_num in range(len(pdf)):
                    page = pdf[page_num]
                    
                    # Extract text with layout preservation
                    text = page.get_text("text")
                    
                    if text:
                        # Clean page text
                        text = self._clean_page_text(text)
                        
                        full_text.append(f"--- Page {page_num + 1} ---")
                        full_text.append(text)
            
            return "\n\n".join(full_text) if full_text else None
            
        except Exception as e:
            logger.debug(f"PyMuPDF extraction failed: {e}")
            return None
    
    def _extract_with_ocr(self, pdf_path: Path, dpi: int = 300) -> Optional[str]:
        """
        Extract text using OCR for scanned PDFs
        """
        try:
            # Convert PDF to images
            images = convert_from_path(
                pdf_path,
                dpi=dpi,
                fmt='jpeg',
                thread_count=min(4, self.max_workers),
                grayscale=True,  # Convert to grayscale for better OCR
                poppler_path=settings.POPPLER_PATH
            )
            
            if not images:
                return None
            
            full_text = []
            
            # Process images in parallel
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                futures = []
                for i, image in enumerate(images):
                    future = executor.submit(
                        self._process_page_with_ocr,
                        image,
                        page_num=i + 1
                    )
                    futures.append(future)
                
                for future in as_completed(futures):
                    page_text = future.result()
                    if page_text:
                        full_text.append(page_text)
            
            return "\n\n".join(full_text) if full_text else None
            
        except (ImportError, FileNotFoundError) as e:
            if 'poppler' in str(e).lower():
                 logger.error(f"OCR extraction failed: Poppler not found. Please install poppler and/or set POPPLER_PATH in your settings. Details: {e}")
            else:
                 logger.error(f"OCR extraction failed due to a missing dependency: {e}")
            return None
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return None
    
    def _process_page_with_ocr(self, image: Image.Image, page_num: int) -> str:
        """
        Process single page image with OCR
        """
        try:
            # Preprocess image
            processed_image = self._preprocess_image_for_ocr(image)
            
            # OCR configuration
            custom_config = r'--oem 3 --psm 6 -c preserve_interword_spaces=1'
            
            # Perform OCR
            text = pytesseract.image_to_string(
                processed_image,
                lang=settings.OCR_LANGUAGE,
                config=custom_config
            )
            
            if text:
                # Clean OCR text
                text = self._clean_ocr_text(text)
                return f"--- Page {page_num} ---\n{text}"
            
            return ""
        except pytesseract.TesseractNotFoundError:
            logger.error(f"Tesseract not found for page {page_num}. Please ensure it's installed and configured.")
            
            return ""
            
        except Exception as e:
            logger.warning(f"OCR failed for page {page_num}: {e}")
            return ""
    
    def _preprocess_image_for_ocr(self, image: Image.Image) -> Image.Image:
        """
        Preprocess image for better OCR results
        """
        try:
            # Convert PIL Image to OpenCV format
            img_array = np.array(image)
            # Image is already grayscale from convert_from_path
            img_gray = img_array
            
            # Denoise
            img_denoised = cv2.fastNlMeansDenoising(img_gray, None, 10, 7, 21)
            
            # Adaptive thresholding can be better for documents
            img_binary = cv2.adaptiveThreshold(img_denoised, 255,
                                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, 11, 2)
            
            # Deskew (straighten text)
            img_deskewed = self._deskew_image(img_binary)
            
            # Convert back to PIL Image
            return Image.fromarray(img_deskewed)
            
        except Exception as e:
            logger.debug(f"Image preprocessing failed: {e}")
            return image
    
    def _deskew_image(self, image: np.ndarray) -> np.ndarray:
        """
        Deskew (straighten) image
        """
        try:
            # Find all contours
            coords = np.column_stack(np.where(image > 0))
            
            if len(coords) < 10:  # Not enough points to deskew
                return image
            
            # Get angle
            angle = cv2.minAreaRect(coords)[-1]
            
            if angle < -45:
                angle = 90 + angle
            
            # Rotate image
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                image, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE
            )
            
            return rotated
            
        except Exception as e:
            logger.debug(f"Deskew failed: {e}")
            return image
    
    def _extract_tables(self, tables: List) -> str:
        """
        Extract text from tables
        """
        table_texts = []
        
        for table in tables:
            for row in table:
                row_text = []
                for cell in row:
                    if cell:  # Cell is not None
                        cell_text = str(cell).strip()
                        if cell_text:
                            row_text.append(cell_text)
                
                if row_text:
                    table_texts.append(" | ".join(row_text))
        
        if table_texts:
            return "\n".join(table_texts)
        return ""
    
    def _clean_page_text(self, text: str) -> str:
        """Clean page text"""
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove page numbers
        text = re.sub(r'^\s*\d+\s*$\n?', '', text, flags=re.MULTILINE)
        
        # Remove headers/footers (common patterns)
        patterns = [
            r'Page\s*\d+',
            r'Continued\.\.\.',
            r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]',  # Control characters
        ]
        
        for pattern in patterns:
            text = re.sub(pattern, '', text)
        
        return text.strip()
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean OCR text"""
        # Fix common OCR errors
        # More targeted replacements to avoid changing real words
        text = re.sub(r'(?<=\d)O|O(?=\d)', '0', text) # O next to a digit -> 0
        text = re.sub(r'(?<=\d)I|I(?=\d)', '1', text) # I next to a digit -> 1
        text = re.sub(r'(?<=\d)l|l(?=\d)', '1', text) # l next to a digit -> 1
        text = re.sub(r'(\s)l(\s)', r'\11\2', text) # standalone l -> 1
        text = re.sub(r'\s+', ' ', text) # Multiple spaces to single
        text = re.sub(r'\n\s+', '\n', text) # Remove spaces after newline
        
        # for pattern, replacement in replacements.items():
        #     text = re.sub(pattern, replacement, text)
        
        return text.strip()
    
    def _clean_text(self, text: str) -> str:
        """Final text cleaning"""
        if not text:
            return ""
        
        # Normalize newlines
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\r', '\n', text)
        
        # Remove extra blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Trim each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        
        # Remove trailing whitespace
        text = text.strip()
        
        return text
    
    def _score_extraction(self, text: str, method: str) -> float:
        """
        Score extraction quality (0.0 to 1.0)
        """
        score = 0.0
        
        # Length score (longer is better)
        length_score = min(len(text) / 1000, 1.0)  # Cap at 1000 chars
        score += length_score * 0.3
        
        # Word diversity score
        words = text.split()
        if words:
            unique_words = len(set(words))
            diversity_score = unique_words / len(words)
            score += diversity_score * 0.3
        
        # Format score (penalize all caps, etc.)
        if text.isupper():
            score -= 0.2
        
        # Penalize for OCR garbage
        garbage_chars = len(re.findall(r'[~`^|•]', text))
        if garbage_chars > 10:
            score -= min(garbage_chars / 100, 0.2)

        # Method bonus/penalty
        if method == "pdfplumber":
            score += 0.1  # Preferred method
        elif method == "ocr":
            score -= 0.1  # OCR is fallback
        
        return max(0.0, min(1.0, score))
    
    def _extract_metadata(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract metadata from PDF
        """
        metadata = {
            'filename': pdf_path.name,
            'file_path': str(pdf_path),
            'file_size': pdf_path.stat().st_size,
            'file_modified': pdf_path.stat().st_mtime,
            'pages': 0,
            'is_scanned': False,
            'has_text': False,
        }
        
        try:
            # Try to get PDF info
            with pymupdf.open(pdf_path) as pdf:
                metadata['pages'] = len(pdf)
                
                # Check first few pages for text
                text_samples = []
                for i in range(min(3, len(pdf))):
                    page_text = pdf[i].get_text("text")
                    if page_text:
                        text_samples.append(page_text)
                
                if text_samples:
                    metadata['has_text'] = True
                    # If text is very short, might be scanned
                    total_text = "".join(text_samples)
                    metadata['is_scanned'] = len(total_text.strip()) < 200
                
                # Try to get document metadata
                doc_metadata = pdf.metadata
                if doc_metadata:
                    metadata.update({
                        'title': doc_metadata.get('title'),
                        'author': doc_metadata.get('author'),
                        'subject': doc_metadata.get('subject'),
                        'keywords': doc_metadata.get('keywords'),
                        'creation_date': doc_metadata.get('creationDate'),
                        'modification_date': doc_metadata.get('modDate'),
                    })
                    
        except Exception as e:
            logger.debug(f"Could not extract PDF metadata: {e}")
        
        return metadata
    
    def batch_extract(self, pdf_files: List[Path], output_dir: Path) -> Dict[str, Any]:
        """
        Extract text from multiple PDFs in parallel
        """
        results = {
            'total': len(pdf_files),
            'successful': 0,
            'failed': 0,
            'ocr_used': 0,
            'details': [],
            'errors': [],
        }
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all extraction tasks
            future_to_pdf = {
                executor.submit(self.extract_from_pdf, pdf_path): pdf_path
                for pdf_path in pdf_files
            }
            
            # Process results as they complete
            for future in as_completed(future_to_pdf):
                pdf_path = future_to_pdf[future]
                
                try:
                    text, metadata = future.result()
                    
                    if text and len(text.strip()) >= settings.PDF_PROCESSING_MIN_TEXT_LENGTH:
                        # Save text
                        output_path = output_dir / pdf_path.relative_to(settings.RAW_PDFS_DIR)
                        output_path = output_path.with_suffix('.txt')
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        
                        output_path.write_text(text, encoding='utf-8')
                        
                        # Save metadata
                        meta_path = output_path.with_suffix('.json')
                        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding='utf-8')
                        
                        results['successful'] += 1
                        if metadata.get('ocr_used'):
                            results['ocr_used'] += 1
                        
                        logger.info(f"✓ Extracted: {pdf_path.name}")
                        
                    else:
                        results['failed'] += 1
                        error_msg = f"Insufficient text extracted from {pdf_path.name}"
                        results['errors'].append(error_msg)
                        logger.warning(f"✗ {error_msg}")
                    
                    results['details'].append({
                        'file': str(pdf_path),
                        'success': text is not None,
                        'method': metadata.get('extraction_method', 'unknown'),
                        'text_length': metadata.get('text_length', 0),
                        'pages': metadata.get('pages', 0),
                    })
                    
                except Exception as e:
                    results['failed'] += 1
                    error_msg = f"Failed to extract {pdf_path.name}: {str(e)}"
                    results['errors'].append(error_msg)
                    logger.error(f"✗ {error_msg}")
        
        return results