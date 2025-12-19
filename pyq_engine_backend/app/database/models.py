from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, JSON, ForeignKey, Enum, Date
from sqlalchemy.orm import relationship, DeclarativeBase
from sqlalchemy.sql import func
import enum
import datetime

class Base(DeclarativeBase):
    pass

class ExamType(enum.Enum):
    """Types of exams"""
    MID_SEM = "mid_sem"
    END_SEM = "end_sem"
    SUPPLEMENTARY = "supplementary"
    PRACTICAL = "practical"
    QUIZ = "quiz"

class DifficultyLevel(enum.Enum):
    """Difficulty levels"""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"

class SectionType(enum.Enum):
    """Exam sections"""
    SECTION_A = "section_a"
    SECTION_B = "section_b"
    SECTION_C = "section_c"
    OTHER = "other"

class QuestionPaper(Base):
    """Question paper metadata"""
    __tablename__ = "question_papers"
    
    id = Column(Integer, primary_key=True, index=True)
    paper_id = Column(String(100), unique=True, index=True)  # Unique identifier
    title = Column(String(500), nullable=False)
    branch = Column(String(50), index=True, nullable=False)
    semester = Column(Integer, index=True, nullable=False)
    subject = Column(String(100), index=True, nullable=False)
    subject_code = Column(String(20), index=True)
    year = Column(Integer, index=True, nullable=False)
    exam_type = Column(Enum(ExamType), nullable=False)
    month = Column(String(20))  # Nov, Apr, etc.
    
    # File info
    file_path = Column(String(500))
    file_size = Column(Integer)
    pages = Column(Integer)
    is_scanned = Column(Boolean, default=False)
    extraction_method = Column(String(50))
    
    # Statistics
    total_questions = Column(Integer, default=0)
    total_marks = Column(Integer, default=0)
    duration = Column(Integer)  # in minutes
    
    # Processing status
    is_processed = Column(Boolean, default=False)
    processing_status = Column(String(50), default="pending")
    processing_error = Column(Text)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    processed_at = Column(DateTime)
    
    # Relationships
    questions = relationship("Question", back_populates="paper", cascade="all, delete-orphan")
    sections = relationship("PaperSection", back_populates="paper", cascade="all, delete-orphan")

class PaperSection(Base):
    """Sections within a question paper"""
    __tablename__ = "paper_sections"
    
    id = Column(Integer, primary_key=True, index=True)
    paper_id = Column(Integer, ForeignKey("question_papers.id"), nullable=False)
    section_type = Column(Enum(SectionType), nullable=False)
    section_name = Column(String(100))
    instructions = Column(Text)
    
    # Marks info
    marks_per_question = Column(Integer)
    total_questions = Column(Integer)
    total_marks = Column(Integer)
    
    # Questions in this section
    questions = relationship("Question", back_populates="section")
    
    # Relationships
    paper = relationship("QuestionPaper", back_populates="sections")

class Question(Base):
    """Individual question"""
    __tablename__ = "questions"
    
    id = Column(Integer, primary_key=True, index=True)
    question_id = Column(String(100), unique=True, index=True)
    
    # Foreign keys
    paper_id = Column(String(100), ForeignKey("question_papers.paper_id"), nullable=False)
    section_id = Column(Integer, ForeignKey("paper_sections.id"))
    
    # Question info
    question_number = Column(String(20), nullable=False)  # "1", "2(a)", "3(b)(i)"
    full_question_number = Column(String(50))  # Full hierarchical number
    text = Column(Text, nullable=False)
    clean_text = Column(Text)  # Cleaned version
    
    # Marks and difficulty
    marks = Column(Integer)
    difficulty = Column(Enum(DifficultyLevel), default=DifficultyLevel.MEDIUM)
    difficulty_score = Column(Float)  # 0.0 to 1.0
    
    # Topic classification
    topic = Column(String(200), index=True)
    subtopic = Column(String(200))
    topic_confidence = Column(Float)
    keywords = Column(JSON)  # List of keywords
    
    # Sub-questions
    parent_question_id = Column(Integer, ForeignKey("questions.id"))
    is_sub_question = Column(Boolean, default=False)
    sub_questions = Column(JSON)  # Store hierarchical structure
    
    # Analysis
    frequency = Column(Integer, default=1)  # How often this appears across years
    importance_score = Column(Float, default=0.0)
    probability_score = Column(Float, default=0.0)
    
    # Text features
    word_count = Column(Integer)
    sentence_count = Column(Integer)
    contains_diagram = Column(Boolean, default=False)
    contains_table = Column(Boolean, default=False)
    contains_code = Column(Boolean, default=False)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    
    # Relationships
    paper = relationship("QuestionPaper", back_populates="questions")
    section = relationship("PaperSection", back_populates="questions")
    parent = relationship("Question", remote_side=[id], backref="children")

class Topic(Base):
    """Topic taxonomy"""
    __tablename__ = "topics"
    
    id = Column(Integer, primary_key=True, index=True)
    subject = Column(String(100), index=True, nullable=False)
    topic_name = Column(String(200), nullable=False)
    topic_code = Column(String(50), unique=True)
    parent_topic_id = Column(Integer, ForeignKey("topics.id"))
    level = Column(Integer, default=1)  # 1: Main topic, 2: Subtopic, etc.
    
    # Description
    description = Column(Text)
    keywords = Column(JSON)  # Associated keywords
    
    # Statistics
    total_questions = Column(Integer, default=0)
    total_marks = Column(Integer, default=0)
    frequency = Column(Integer, default=0)
    weightage_percentage = Column(Float, default=0.0)
    
    # Syllabus mapping
    syllabus_unit = Column(String(50))
    is_important = Column(Boolean, default=False)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    
    # Relationships
    parent = relationship("Topic", remote_side=[id], backref="children")

class Prediction(Base):
    """Prediction results"""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    prediction_id = Column(String(100), unique=True, index=True)
    
    # Target
    branch = Column(String(50), index=True, nullable=False)
    semester = Column(Integer, index=True, nullable=False)
    subject = Column(String(100), index=True, nullable=False)
    exam_type = Column(Enum(ExamType), nullable=False)
    year = Column(Integer, index=True, nullable=False)  # Year for which prediction is made
    
    # Prediction results
    predicted_questions = Column(JSON)  # List of question IDs with probabilities
    topics_weightage = Column(JSON)  # Topic-wise weightage
    marks_distribution = Column(JSON)  # Predicted marks distribution
    
    # Confidence metrics
    confidence_score = Column(Float)
    accuracy_score = Column(Float)  # Will be updated after actual exam
    
    # Model info
    model_version = Column(String(50))
    features_used = Column(JSON)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    expires_at = Column(DateTime)  # When prediction expires
    
    # Relationships
    model_papers = relationship("ModelPaper", back_populates="prediction")

class ModelPaper(Base):
    """Generated model papers"""
    __tablename__ = "model_papers"
    
    id = Column(Integer, primary_key=True, index=True)
    model_paper_id = Column(String(100), unique=True, index=True)
    
    # Source prediction
    prediction_id = Column(Integer, ForeignKey("predictions.id"))
    
    # Paper info
    title = Column(String(500), nullable=False)
    branch = Column(String(50), index=True, nullable=False)
    semester = Column(Integer, index=True, nullable=False)
    subject = Column(String(100), index=True, nullable=False)
    
    # Structure
    sections = Column(JSON)  # Section-wise questions
    total_questions = Column(Integer)
    total_marks = Column(Integer)
    duration = Column(Integer)  # in minutes
    
    # Coverage
    topics_covered = Column(JSON)
    difficulty_distribution = Column(JSON)
    
    # Generation info
    generation_strategy = Column(String(50))  # "balanced", "difficulty_focused", etc.
    constraints = Column(JSON)  # Generation constraints
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    
    # Relationships
    prediction = relationship("Prediction", back_populates="model_papers")

class UserQuery(Base):
    """User search queries"""
    __tablename__ = "user_queries"
    
    id = Column(Integer, primary_key=True, index=True)
    query_id = Column(String(100), unique=True, index=True)
    
    # Query info
    search_text = Column(Text)
    filters = Column(JSON)  # Applied filters
    
    # User info (anonymous or authenticated)
    user_session = Column(String(100))
    user_id = Column(Integer, nullable=True)
    
    # Results
    result_count = Column(Integer)
    result_ids = Column(JSON)  # IDs of returned questions
    
    # Performance
    response_time = Column(Float)  # in seconds
    clicked_results = Column(JSON)  # Which results were clicked
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Analytics(Base):
    """Analytics data"""
    __tablename__ = "analytics"
    
    id = Column(Integer, primary_key=True, index=True)
    
    # Date
    date = Column(Date, index=True, nullable=False)
    hour = Column(Integer)  # 0-23
    
    # Metrics
    total_queries = Column(Integer, default=0)
    total_predictions = Column(Integer, default=0)
    total_model_papers = Column(Integer, default=0)
    
    # Popular searches
    popular_searches = Column(JSON)
    popular_subjects = Column(JSON)
    
    # Performance
    avg_response_time = Column(Float)
    error_rate = Column(Float)
    
    # User engagement
    unique_users = Column(Integer)
    returning_users = Column(Integer)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)