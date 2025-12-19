import time
from fastapi import Request
from fastapi.responses import JSONResponse
from typing import Callable
import json
from app.core.logger import logger
from app.core.config import settings

class RateLimiter:
    """Simple rate limiter middleware"""
    
    def __init__(self):
        self.requests = {}
        
    async def __call__(self, request: Request, call_next):
        # Get client IP
        client_ip = request.client.host
        
        # Get current minute
        current_minute = int(time.time() // 60)
        
        # Initialize counter for this minute
        if client_ip not in self.requests:
            self.requests[client_ip] = {}
        
        if current_minute not in self.requests[client_ip]:
            self.requests[client_ip][current_minute] = 0
        
        # Check rate limit
        if self.requests[client_ip][current_minute] >= 100:  # 100 requests per minute
            return JSONResponse(
                status_code=429,
                content={
                    "error": "Rate limit exceeded",
                    "detail": "Too many requests. Please try again later."
                }
            )
        
        # Increment counter
        self.requests[client_ip][current_minute] += 1
        
        # Clean up old entries (older than 5 minutes)
        for ip in list(self.requests.keys()):
            for minute in list(self.requests[ip].keys()):
                if minute < current_minute - 5:
                    del self.requests[ip][minute]
        
        # Process request
        response = await call_next(request)
        return response

async def request_logging_middleware(request: Request, call_next: Callable):
    """Log all requests"""
    start_time = time.time()
    
    # Log request
    logger.info(f"Request: {request.method} {request.url.path}")
    
    # Process request
    response = await call_next(request)
    
    # Calculate processing time
    process_time = time.time() - start_time
    
    # Log response
    logger.info(
        f"Response: {request.method} {request.url.path} "
        f"Status: {response.status_code} Time: {process_time:.3f}s"
    )
    
    # Add header with processing time
    response.headers["X-Process-Time"] = str(process_time)
    
    return response

async def error_handling_middleware(request: Request, call_next: Callable):
    """Handle errors gracefully"""
    try:
        return await call_next(request)
    except Exception as e:
        logger.error(f"Unhandled error: {e}", exc_info=True)
        
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "detail": str(e) if settings.DEBUG else "An unexpected error occurred"
            }
        )

async def cors_middleware(request: Request, call_next: Callable):
    """Handle CORS"""
    response = await call_next(request)
    
    # Add CORS headers
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "*"
    response.headers["Access-Control-Allow-Credentials"] = "true"
    
    return response