"""Pytest configuration providing isolated test database and storage."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Configure isolated test environment before importing app
TEST_TMP = Path(__file__).resolve().parent / ".pytest_tmp"
TEST_TMP.mkdir(parents=True, exist_ok=True)
os.environ["DATABASE_URL"] = f"sqlite:///{(TEST_TMP / 'test_medal.db').as_posix()}"
os.environ["LOCAL_STORAGE_PATH"] = str(TEST_TMP / "storage")
os.environ["REDIS_ENABLED"] = "false"
os.environ["SEED_DEMO_USERS"] = "true"

from app.core.config import get_settings

get_settings.cache_clear()

from app.database.base import Base
from app.database.session import get_db
from app.main import app
from app.services.bootstrap import ensure_roles_and_seed_users


@pytest.fixture(scope="session")
def test_engine():
    db_file = TEST_TMP / "test_medal.db"
    if db_file.exists():
        db_file.unlink()
    eng = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    Base.metadata.create_all(bind=eng)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=eng, future=True)
    db = TestingSession()
    try:
        ensure_roles_and_seed_users(db)
    finally:
        db.close()
    yield eng
    eng.dispose()


@pytest.fixture()
def client(test_engine):
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
