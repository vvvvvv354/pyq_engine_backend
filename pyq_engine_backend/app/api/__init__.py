from app.api.papers import router as papers_router
from app.api.questions import router as questions_router
from app.api.predictions import router as predictions_router
from app.api.model_papers import router as model_papers_router

# Combine all routers
routers = [
    papers_router,
    questions_router,
    predictions_router,
    model_papers_router,
]

# This will be imported in main.py