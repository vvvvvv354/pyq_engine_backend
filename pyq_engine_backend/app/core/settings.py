"""
Configuration settings for the PYQ Engine
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from pydantic import BaseSettings, Field, validator
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings with environment variables"""
    
    # Application
    APP_NAME: str = "PYQ Engine"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    
    # Server
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 8000))
    WORKERS: int = int(os.getenv("WORKERS", 4))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./data/database/pyq_engine.db")
    DATABASE_ECHO: bool = os.getenv("DATABASE_ECHO", "False").lower() == "true"
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_PDFS_DIR: Path = DATA_DIR / "raw_pdfs"
    EXTRACTED_TEXT_DIR: Path = DATA_DIR / "extracted_text"
    PARSED_QUESTIONS_DIR: Path = DATA_DIR / "parsed_questions"
    METADATA_DIR: Path = DATA_DIR / "metadata"
    MODELS_DIR: Path = DATA_DIR / "models"
    LOGS_DIR: Path = BASE_DIR / "logs"
    
    # OCR Configuration
    TESSERACT_PATH: Optional[str] = os.getenv("TESSERACT_PATH")
    OCR_LANGUAGE: str = os.getenv("OCR_LANGUAGE", "eng")
    OCR_MIN_CONFIDENCE: int = int(os.getenv("OCR_MIN_CONFIDENCE", 70))
    USE_OCR: bool = os.getenv("USE_OCR", "True").lower() == "true"
    
    # Scraping Configuration
    SCRAPER_TIMEOUT: int = int(os.getenv("SCRAPER_TIMEOUT", 30))
    SCRAPER_MAX_RETRIES: int = int(os.getenv("SCRAPER_MAX_RETRIES", 3))
    SCRAPER_DELAY: float = float(os.getenv("SCRAPER_DELAY", 1.0))
    USER_AGENT: str = os.getenv("USER_AGENT", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
    
    # ML Model Configuration
    USE_ML_MODELS: bool = os.getenv("USE_ML_MODELS", "True").lower() == "true"
    MODEL_CACHE_DIR: Path = MODELS_DIR / "trained_models"
    
    # Security
    SECRET_KEY: str = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
    API_KEY: Optional[str] = os.getenv("API_KEY")
    
    # CORS Configuration
    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8000").split(",")
    )
    
    # File Upload Limits
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", 10 * 1024 * 1024))  # 10MB
    UPLOAD_CHUNK_SIZE: int = int(os.getenv("UPLOAD_CHUNK_SIZE", 8192))
    RATE_LIMIT: str = os.getenv("RATE_LIMIT", "100/minute")
    
    # Cache Configuration
    CACHE_TTL: int = int(os.getenv("CACHE_TTL", 3600))
    REDIS_URL: Optional[str] = os.getenv("REDIS_URL")
    
    # Subjects Configuration
    SUBJECTS: Dict[str, List[str]] = {
        "Computer Organization and Architecture": [
            "Instruction Set Architecture",
            "CPU design",
            "ALU",
            "Control Unit",
            "Pipelining",
            "RISC",
            "CISC",
            "Cache memory",
            "Virtual memory",
            "Addressing modes",
            "Instruction cycle",
            "I/O organization",
            "Performance metrics"
        ],
        "Database Management Systems": [
            "ER modeling",
            "Relational model",
            "SQL",
            "Normalization",
            "Transactions",
            "ACID properties",
            "Indexing",
            "Query optimization",
            "Concurrency control",
            "Deadlocks",
            "Recovery techniques"
        ],
        "Formal Language and Automata Theory": [
            "Regular languages",
            "Finite automata",
            "DFA",
            "NFA",
            "Regular expressions",
            "Context-free grammars",
            "Pushdown automata",
            "Turing machines",
            "Chomsky hierarchy",
            "Decidability",
            "Pumping lemma"
        ],
        "Probability and Statistics": [
            "Random variables",
            "Probability distributions",
            "Bayes theorem",
            "Expectation",
            "Variance",
            "Sampling",
            "Hypothesis testing",
            "Confidence intervals",
            "Correlation",
            "Regression",
            "Statistical inference"
        ],
        "Web Technologies": [
            "HTML5",
            "CSS3",
            "JavaScript",
            "DOM",
            "HTTP",
            "HTTPS",
            "Client-server model",
            "REST APIs",
            "Responsive design",
            "Web security basics",
            "Frontend-backend integration"
        ],
        "Systems and Signal Processing": [
            "Signals and systems",
            "Continuous signals",
            "Discrete signals",
            "Fourier transform",
            "Laplace transform",
            "Sampling theorem",
            "Filters",
            "Convolution",
            "Frequency analysis",
            "Signal reconstruction"
        ],
        "Computer Networks": [
            "OSI model",
            "TCP/IP",
            "Routing algorithms",
            "Switching",
            "Congestion control",
            "Network security",
            "DNS",
            "HTTP",
            "Wireless networks",
            "IP addressing",
            "Network protocols"
        ],
        "Operating Systems": [
            "Process management",
            "Threads",
            "Scheduling algorithms",
            "Memory management",
            "Virtual memory",
            "Deadlocks",
            "File systems",
            "I/O systems",
            "Synchronization",
            "System calls"
        ],
        "Software Engineering": [
            "SDLC",
            "Requirement analysis",
            "Software design",
            "UML diagrams",
            "Testing strategies",
            "Maintenance",
            "Agile methodology",
            "Version control",
            "Software metrics",
            "Project management"
        ],
        "Design and Analysis of Algorithms": [
            "Time complexity",
            "Space complexity",
            "Asymptotic analysis",
            "Divide and conquer",
            "Greedy algorithms",
            "Dynamic programming",
            "Backtracking",
            "Graph algorithms",
            "NP-completeness"
        ],
        "Principles of Artificial Intelligence": [
            "Search algorithms",
            "Knowledge representation",
            "Heuristic search",
            "Game playing",
            "Machine learning basics",
            "Expert systems",
            "Reasoning",
            "Planning",
            "Intelligent agents"
        ],
        "Web Programming": [
            "Client-side scripting",
            "Server-side scripting",
            "MVC architecture",
            "Web frameworks",
            "APIs",
            "Session management",
            "Authentication",
            "Database connectivity",
            "Deployment basics"
        ],
        "Agile Software Development": [
            "Agile principles",
            "Scrum",
            "Sprint planning",
            "User stories",
            "Continuous integration",
            "Iterative development",
            "Test-driven development",
            "Agile metrics",
            "DevOps basics"
        ],
        "Mathematical Foundations for Data Science and Security": [
            "Linear algebra",
            "Probability theory",
            "Optimization",
            "Graph theory",
            "Cryptography basics",
            "Hashing",
            "Number theory",
            "Data modeling",
            "Security mathematics"
        ],
        "Engineering Economics and Accountancy": [
            "Cost analysis",
            "Break-even analysis",
            "Depreciation",
            "Time value of money",
            "Financial statements",
            "Budgeting",
            "Economic decision making",
            "Capital investment analysis"
        ],
        "Introduction to Machine Learning": [
            "Supervised learning",
            "Unsupervised learning",
            "Regression",
            "Classification",
            "Clustering",
            "Model evaluation",
            "Overfitting",
            "Feature engineering",
            "Training and testing"
        ],
        "Image Processing": [
            "Image representation",
            "Spatial domain processing",
            "Frequency domain processing",
            "Filtering",
            "Edge detection",
            "Image enhancement",
            "Segmentation",
            "Morphological operations"
        ],
        "Quantum Computing for Machine Learning": [
            "Qubits",
            "Quantum gates",
            "Superposition",
            "Entanglement",
            "Quantum circuits",
            "Quantum algorithms",
            "Hybrid quantum-classical models",
            "Quantum advantage",
            "Machine learning acceleration"
        ],
        "UI/UX Design": [
            "User-centered design",
            "Usability",
            "Wireframing",
            "Prototyping",
            "Design thinking",
            "Accessibility",
            "Interaction design",
            "Visual hierarchy",
            "User research",
            "Design systems"
        ],
        "Extra and Co-Curricular Activities": [
            "Communication skills",
            "Teamwork",
            "Leadership",
            "Problem solving",
            "Ethics",
            "Innovation",
            "Professional development",
            "Lifelong learning"
        ]
    }
    
    # Exam Patterns
    EXAM_PATTERNS: Dict[str, Any] = {
        "default": {
            "sections": ["A", "B", "C"],
            "marks_distribution": {
                "section_a": {
                    "type": "short",
                    "marks_per_question": 2,
                    "total_questions": 10,
                    "choice": "answer_all"
                },
                "section_b": {
                    "type": "medium",
                    "marks_per_question": 5,
                    "total_questions": 6,
                    "choice": "answer_any_4"
                },
                "section_c": {
                    "type": "long",
                    "marks_per_question": 10,
                    "total_questions": 4,
                    "choice": "answer_any_2"
                }
            },
            "duration": 180,
            "total_marks": 100
        },
        "engineering": {
            "sections": ["A", "B", "C"],
            "marks_distribution": {
                "section_a": {
                    "type": "short",
                    "marks_per_question": 2,
                    "total_questions": 20,
                    "choice": "answer_all"
                },
                "section_b": {
                    "type": "medium",
                    "marks_per_question": 5,
                    "total_questions": 5,
                    "choice": "answer_any_3"
                },
                "section_c": {
                    "type": "long",
                    "marks_per_question": 10,
                    "total_questions": 5,
                    "choice": "answer_any_3"
                }
            },
            "duration": 180,
            "total_marks": 100
        }
    }
    
    # Departments and Branches
    DEPARTMENTS: Dict[str, List[str]] = {
        "CSE": ["Computer Science and Engineering", "CSE-AIML", "CSE-DS"],
        "ECE": ["Electronics and Communication Engineering"],
        "EEE": ["Electrical and Electronics Engineering"],
        "MECH": ["Mechanical Engineering"],
        "CIVIL": ["Civil Engineering"],
        "IT": ["Information Technology"]
    }
    
    # Semester Mapping
    SEMESTER_MAPPING: Dict[int, List[str]] = {
        1: ["Mathematics", "Physics", "Chemistry", "Engineering Graphics"],
        2: ["Mathematics", "Programming", "Basic Electronics", "Engineering Mechanics"],
        3: ["Data Structures", "Digital Logic", "Discrete Mathematics", "Economics"],
        4: ["Computer Organization", "Database Systems", "Operating Systems", "Probability"],
        5: ["Computer Networks", "Software Engineering", "Theory of Computation", "Web Technologies"],
        6: ["Artificial Intelligence", "Machine Learning", "Computer Graphics", "Cyber Security"],
        7: ["Cloud Computing", "Big Data", "IoT", "Project Work"],
        8: ["Electives", "Project Work", "Internship"]
    }
    
    # Classification Thresholds
    CLASSIFICATION_THRESHOLDS: Dict[str, float] = {
        "topic_confidence": 0.6,
        "difficulty_confidence": 0.5,
        "subject_match": 0.7,
        "marks_detection": 0.8
    }
    
    # Prediction Weights
    PREDICTION_WEIGHTS: Dict[str, float] = {
        "frequency": 0.4,
        "recency": 0.3,
        "difficulty": 0.1,
        "marks": 0.2
    }
    
    # Difficulty Classification
    DIFFICULTY_CLASSES: List[str] = ["easy", "medium", "hard"]
    
    # Difficulty Thresholds
    DIFFICULTY_THRESHOLDS: Dict[str, Dict[str, int]] = {
        "marks": {
            "easy": 3,
            "medium": 7,
            "hard": 10
        },
        "word_count": {
            "easy": 50,
            "medium": 100,
            "hard": 200
        }
    }
    
    @validator("BASE_DIR", "DATA_DIR", "RAW_PDFS_DIR", "EXTRACTED_TEXT_DIR", 
               "PARSED_QUESTIONS_DIR", "METADATA_DIR", "MODELS_DIR", "LOGS_DIR")
    def create_dirs(cls, v: Path) -> Path:
        """Create directories if they don't exist"""
        v.mkdir(parents=True, exist_ok=True)
        return v
    
    @validator("CORS_ORIGINS", pre=True)
    def parse_cors_origins(cls, v):
        """Parse CORS origins from string or list"""
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                # JSON array string
                import json
                return json.loads(v)
            else:
                # Comma-separated string
                return [origin.strip() for origin in v.split(",")]
        return v
    
    def load_yaml_config(self, config_path: Optional[Path] = None) -> Dict[str, Any]:
        """Load additional configuration from YAML file"""
        if config_path is None:
            config_path = self.BASE_DIR / "config.yaml"
        
        if config_path.exists():
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def get_subject_topics(self, subject: str) -> List[str]:
        """Get topics for a subject"""
        return self.SUBJECTS.get(subject, [])
    
    def get_all_subjects(self) -> List[str]:
        """Get all available subjects"""
        return list(self.SUBJECTS.keys())
    
    def get_exam_pattern(self, pattern_name: str = "default") -> Dict[str, Any]:
        """Get exam pattern by name"""
        return self.EXAM_PATTERNS.get(pattern_name, self.EXAM_PATTERNS["default"])
    
    def get_department_branches(self, department: str) -> List[str]:
        """Get branches for a department"""
        return self.DEPARTMENTS.get(department, [])
    
    def get_semester_subjects(self, semester: int) -> List[str]:
        """Get subjects for a semester"""
        return self.SEMESTER_MAPPING.get(semester, [])

# Create global settings instance
settings = Settings()

# Export settings
__all__ = ["settings"]