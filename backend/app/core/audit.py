"""Audit logging helper ensuring sensitive patient identifiers are never recorded."""

from __future__ import annotations

from typing import Any
from sqlalchemy.orm import Session

from app.models.entities import AuditLog

FORBIDDEN_LOG_KEYS = {"patient_name", "patient_id", "dob", "birth_date", "ssn", "phone"}


def record_audit_event(
    db: Session,
    user_id: int | None,
    action: str,
    resource_type: str,
    resource_id: str | int = "",
    details: dict[str, Any] | None = None,
    ip_address: str | None = None,
) -> AuditLog:
    sanitized = {}
    if details:
        for k, v in details.items():
            if k.lower() not in FORBIDDEN_LOG_KEYS:
                sanitized[k] = v

    entry = AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id),
        details_json=sanitized,
        ip_address=ip_address,
    )
    db.add(entry)
    return entry
