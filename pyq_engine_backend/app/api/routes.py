from fastapi import APIRouter

from app.api.endpoints import papers, topics, questions

router = APIRouter()

# Include routers from different endpoint modules
router.include_router(papers.router, prefix="/papers", tags=["Question Papers"])
router.include_router(topics.router, prefix="/topics", tags=["Topics"])
router.include_router(questions.router, prefix="/questions", tags=["Questions"])

# You can add more routers here as your application grows
# For example:
# router.include_router(users.router, prefix="/users", tags=["Users"])