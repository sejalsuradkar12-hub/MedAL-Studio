"""MedAL Studio FastAPI Application Entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure repo root is importable for ml_engine
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.api import analytics, annotations, auth, datasets, projects, training_and_al
from app.core.config import get_settings
from app.database.base import Base
from app.database.session import SessionLocal, engine
from app.services.bootstrap import ensure_roles_and_seed_users

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        ensure_roles_and_seed_users(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "MedAL Studio: Adaptive Multi-Strategy Active Learning Platform for "
        "Cost-Efficient Medical Image Annotation (Research & Annotation Tool; "
        "not an independently validated clinical diagnostic system)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": settings.APP_NAME,
        "research_notice": "Research & annotation platform; unverified AI predictions are provisional.",
    }


prefix = settings.API_PREFIX
app.include_router(auth.router, prefix=prefix)
app.include_router(projects.router, prefix=prefix)
app.include_router(datasets.router, prefix=prefix)
app.include_router(annotations.router, prefix=prefix)
app.include_router(training_and_al.router, prefix=prefix)
app.include_router(analytics.router, prefix=prefix)
