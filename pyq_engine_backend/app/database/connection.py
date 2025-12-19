from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncGenerator, Generator, Optional
import asyncio

from app.core.config import settings
from app.core.logger import logger

is_sqlite = "sqlite" in settings.DATABASE_URL

# Create database engines
engine_args = {"echo": settings.DATABASE_ECHO}

if is_sqlite:
    # For SQLite, pooling is not standard. Use connect_args for thread safety.
    engine_args["connect_args"] = {"check_same_thread": False}
else:
    # For server-based databases like PostgreSQL, configure a connection pool.
    engine_args.update({
        "poolclass": QueuePool,
        "pool_size": 10,
        "max_overflow": 20,
        "pool_pre_ping": True,
    })

engine = create_engine(settings.DATABASE_URL, **engine_args)

# Create session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=Session
)

@contextmanager
def get_db() -> Generator[Session, None, None]:
    """Get database session (synchronous)"""
    with SessionLocal() as db:
        try:
            yield db
            db.commit()
        except Exception as e:
            db.rollback()
            logger.error(f"Database error: {e}")
            raise

def create_tables():
    """Create all tables in the database"""
    from app.database.models import Base
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created successfully")

def drop_tables():
    """Drop all tables (for testing)"""
    from app.database.models import Base
    Base.metadata.drop_all(bind=engine)
    logger.warning("Database tables dropped")

async def get_database_stats() -> dict:
    """Get database statistics asynchronously."""
    from app.database.models import QuestionPaper, Question, Topic
    from sqlalchemy import select, func

    async with AsyncSessionLocal() as session:
        papers_count = await session.scalar(select(func.count(QuestionPaper.id)))
        questions_count = await session.scalar(select(func.count(Question.id)))
        topics_count = await session.scalar(select(func.count(Topic.id)))
        processed_papers_count = await session.scalar(
            select(func.count(QuestionPaper.id)).where(QuestionPaper.is_processed == True)
        )

    stats = {
        "question_papers": papers_count,
        "questions": questions_count,
        "topics": topics_count,
        "processed_papers": processed_papers_count,
    }
    return stats

# Async database support (if using async)
async_engine = None
AsyncSessionLocal = None

# Configure async engine if an async database URL is provided
if settings.ASYNC_DATABASE_URL:
    async_engine_args = {"echo": settings.DATABASE_ECHO}
    is_async_sqlite = "sqlite" in settings.ASYNC_DATABASE_URL

    if is_async_sqlite:
        # aiosqlite does not support pooling parameters
        async_engine_args["connect_args"] = {"check_same_thread": False}
    else:
        # Configuration for async PostgreSQL, etc.
        async_engine_args["pool_size"] = 10
        async_engine_args["max_overflow"] = 20
        async_engine_args["pool_pre_ping"] = True

    async_engine = create_async_engine(settings.ASYNC_DATABASE_URL, **async_engine_args)
    AsyncSessionLocal = sessionmaker(
        async_engine,
        class_=AsyncSession,
        expire_on_commit=False
    )

@asynccontextmanager
async def get_async_db() -> AsyncGenerator[AsyncSession, None]:
    """Get async database session"""
    if AsyncSessionLocal is None:
        raise RuntimeError("Async database not configured")
    
    session = AsyncSessionLocal()
    try:
        yield session
        await session.commit()
    except Exception as e:
        await session.rollback()
        logger.error(f"Async database error: {e}")
        raise
    finally:
        await session.close()

async def init_database():
    """Initialize database with default data asynchronously."""
    from app.database.crud_operations import CRUDOperations
    from app.database.models import Topic
    from sqlalchemy import select
    
    create_tables()
    
    async with AsyncSessionLocal() as session:
        # Check if topics exist
        result = await session.execute(select(Topic).limit(1))
        if result.first() is None:
            logger.info("Adding default topics...")
            crud = CRUDOperations(session)
            
            default_topics = [
                # CSE Subjects
                {"subject": "DAA", "topic_name": "Divide and Conquer", "level": 1},
                {"subject": "DAA", "topic_name": "Greedy Algorithms", "level": 1},
                {"subject": "DAA", "topic_name": "Dynamic Programming", "level": 1},
                {"subject": "DAA", "topic_name": "Backtracking", "level": 1},
                {"subject": "DAA", "topic_name": "Branch and Bound", "level": 1},
                {"subject": "DAA", "topic_name": "NP-Completeness", "level": 1},
                
                {"subject": "OS", "topic_name": "Process Management", "level": 1},
                {"subject": "OS", "topic_name": "Memory Management", "level": 1},
                {"subject": "OS", "topic_name": "File Systems", "level": 1},
                {"subject": "OS", "topic_name": "Deadlocks", "level": 1},
                {"subject": "OS", "topic_name": "Scheduling", "level": 1},
                
                # ECE Subjects
                {"subject": "DSP", "topic_name": "Discrete Time Signals", "level": 1},
                {"subject": "DSP", "topic_name": "Z-Transform", "level": 1},
                {"subject": "DSP", "topic_name": "DFT and FFT", "level": 1},
                {"subject": "DSP", "topic_name": "Filter Design", "level": 1},
                
                # Common
                {"subject": "ALL", "topic_name": "Definitions", "level": 1},
                {"subject": "ALL", "topic_name": "Theorems", "level": 1},
                {"subject": "ALL", "topic_name": "Numerical Problems", "level": 1},
                {"subject": "ALL", "topic_name": "Diagrams", "level": 1},
            ]
            
            for topic_data in default_topics:
                await crud.create_async(Topic(**topic_data))
            
            logger.info(f"Added {len(default_topics)} default topics")
        
    stats = await get_database_stats()
    logger.info(f"Database initialized. Stats: {stats}")