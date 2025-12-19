from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logger import logger
from app.api.routes import router as api_router
from app.database.connection import init_database

# Create the FastAPI app instance
app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
)

# --- Middleware Configuration ---

# Set up CORS (Cross-Origin Resource Sharing)
if settings.DEBUG:
    # Allow all origins in development for ease of use
    origins = ["*"]
else:
    # In production, you should restrict this to your frontend's domain
    # origins = ["https://your-frontend-domain.com"]
    origins = [] # Replace with your actual frontend domain

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # Allows all standard methods
    allow_headers=["*"], # Allows all headers
)

# --- Event Handlers ---

@app.on_event("startup")
async def on_startup():
    """Event handler to run on application startup."""
    logger.info("Application starting up...")
    await init_database()

# --- API Routing ---

# Include the main API router
app.include_router(api_router, prefix="/api/v1")

@app.get("/", tags=["Health Check"])
async def read_root():
    """A simple health check endpoint."""
    return {"status": "ok", "message": f"Welcome to {settings.APP_NAME}"}