"""Bootstrap roles and optional demo accounts cleanly on fresh database initialization."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_password
from app.models.entities import Role, User

DEFAULT_ROLES = [
    ("admin", "Administrator & ML Researcher with full project, dataset, training, and analytics control."),
    ("doctor", "Medical Expert / Radiologist / Pathologist reviewing and verifying image annotations."),
    ("viewer", "Read-only Research Viewer with access to experiments, curves, and cost reports."),
]


def ensure_roles_and_seed_users(db: Session) -> None:
    settings = get_settings()
    role_map: dict[str, Role] = {}
    for name, desc in DEFAULT_ROLES:
        role = db.query(Role).filter(Role.name == name).first()
        if role is None:
            role = Role(name=name, description=desc)
            db.add(role)
            db.flush()
        role_map[name] = role

    if settings.SEED_DEMO_USERS and db.query(User).count() == 0:
        demo_users = [
            (
                "admin@medalstudio.org",
                "Dr. Aarav Kulkarni (Lead Researcher)",
                "Admin@123",
                "admin",
                "Medical AI Research",
            ),
            (
                "doctor@medalstudio.org",
                "Dr. Meera Deshmukh",
                "Doctor@123",
                "doctor",
                "Thoracic Radiology",
            ),
            (
                "pathologist@medalstudio.org",
                "Dr. Kabir Sharma",
                "Doctor@123",
                "doctor",
                "Neuroradiology & Pathology",
            ),
            (
                "viewer@medalstudio.org",
                "Sayali Sathe (Research Viewer)",
                "Viewer@123",
                "viewer",
                "Biomedical Engineering",
            ),
        ]
        for email, full_name, raw_pw, role_name, specialty in demo_users:
            db.add(
                User(
                    email=email,
                    full_name=full_name,
                    password_hash=hash_password(raw_pw),
                    role_id=role_map[role_name].id,
                    specialty=specialty,
                    is_active=True,
                )
            )
    db.commit()
