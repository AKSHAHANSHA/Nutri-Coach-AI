from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Nutri-Coach AI API")

# Set up CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import routers
from app.api.auth import router as auth_router
from app.api.face import router as face_router
from app.api.meal import router as meal_router
from app.api.dashboard import router as dashboard_router
from app.api.models import router as models_router

# Register routers
app.include_router(auth_router, prefix="/auth", tags=["Authentication"])
app.include_router(face_router, prefix="/face", tags=["Face Recognition"])
app.include_router(meal_router, prefix="/meal", tags=["Meal Analysis"])
app.include_router(dashboard_router, prefix="/dashboard", tags=["Dashboard"])
app.include_router(models_router, prefix="/models", tags=["Models"])

@app.get("/")
async def root():
    return {"message": "Welcome to Nutri-Coach AI API"}
