from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum

class ExamType(str, Enum):
    MID_SEM = "mid_sem"
    END_SEM = "end_sem"
    SUPPLEMENTARY = "supplementary"
    PRACTICAL = "practical"

class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

class SectionType(str, Enum):
    SECTION_A = "section_a"
    SECTION_B = "section_b"
    SECTION_C = "section_c"
    OTHER = "other"

# Base schemas
class QuestionBase(BaseModel):
    question_number: str
    text: str
    marks: Optional[int] = None
    difficulty: Optional[DifficultyLevel] = None
    topic: Optional[str] = None
    section: Optional[str] = None

class QuestionCreate(QuestionBase):
    paper_id: str
    year: int
    branch: str
    semester: int
    subject: str

class QuestionResponse(QuestionBase):
    id: str
    paper_id: str
    year: int
    branch: str
    semester: int
    subject: str
    difficulty_score: Optional[float] = None
    topic_confidence: Optional[float] = None
    frequency: Optional[int] = None
    probability_score: Optional[float] = None
    sub_questions: List[Dict] = []
    keywords: List[str] = []
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class QuestionPaperBase(BaseModel):
    title: str
    branch: str
    semester: int
    subject: str
    subject_code: Optional[str] = None
    year: int
    exam_type: ExamType
    month: Optional[str] = None

class QuestionPaperCreate(QuestionPaperBase):
    file_path: Optional[str] = None

class QuestionPaperResponse(QuestionPaperBase):
    id: str
    paper_id: str
    file_path: Optional[str]
    file_size: Optional[int]
    pages: Optional[int]
    is_scanned: bool = False
    total_questions: int
    total_marks: int
    duration: Optional[int]
    is_processed: bool = False
    processing_status: str = "pending"
    created_at: datetime
    updated_at: datetime
    processed_at: Optional[datetime]

    class Config:
        from_attributes = True

class TopicBase(BaseModel):
    subject: str
    topic_name: str
    description: Optional[str] = None
    keywords: Optional[List[str]] = []
    level: int = 1
    is_important: bool = False

class TopicResponse(TopicBase):
    id: int
    topic_code: Optional[str]
    parent_topic_id: Optional[int]
    total_questions: int = 0
    total_marks: int = 0
    frequency: int = 0
    weightage_percentage: float = 0.0
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class PredictionRequest(BaseModel):
    branch: str
    semester: int
    subject: str
    exam_type: ExamType
    year: int = Field(default_factory=lambda: datetime.now().year)
    top_n: int = 20
    include_model_paper: bool = False

class PredictionResponse(BaseModel):
    prediction_id: str
    branch: str
    semester: int
    subject: str
    exam_type: ExamType
    year: int
    predicted_questions: List[Dict]
    topics_weightage: Dict[str, Any]
    marks_distribution: Dict[str, Any]
    confidence_score: float
    model_version: str
    created_at: datetime

class ModelPaperRequest(BaseModel):
    prediction_id: str
    title: str
    total_marks: int = 100
    duration: int = 180
    generation_strategy: str = "balanced"

class ModelPaperResponse(BaseModel):
    model_paper_id: str
    title: str
    branch: str
    semester: int
    subject: str
    sections: List[Dict]
    total_questions: int
    total_marks: int
    duration: int
    topics_covered: Dict[str, Any]
    difficulty_distribution: Dict[str, Any]
    created_at: datetime

class SearchQuery(BaseModel):
    search_text: Optional[str] = None
    branch: Optional[str] = None
    semester: Optional[int] = None
    subject: Optional[str] = None
    topic: Optional[str] = None
    difficulty: Optional[DifficultyLevel] = None
    min_marks: Optional[int] = None
    max_marks: Optional[int] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None
    limit: int = 100
    offset: int = 0

class UploadPaperRequest(BaseModel):
    branch: str
    semester: int
    subject: str
    year: int
    exam_type: ExamType
    title: Optional[str] = None
    subject_code: Optional[str] = None

class BatchProcessRequest(BaseModel):
    input_dir: str
    branch: Optional[str] = None
    semester: Optional[int] = None
    subject: Optional[str] = None
    year: Optional[int] = None
    exam_type: Optional[str] = None

class StatisticsResponse(BaseModel):
    total_papers: int
    total_questions: int
    total_topics: int
    total_predictions: int
    total_model_papers: int
    subjects_covered: List[str]
    years_covered: List[int]
    average_questions_per_paper: float
    average_marks_per_paper: float

class HealthResponse(BaseModel):
    status: str
    database: str
    ocr_status: str
    model_status: str
    timestamp: datetime

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: Optional[int] = None