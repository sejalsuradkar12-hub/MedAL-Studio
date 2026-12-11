"""Project Management, Configuration, and Admin/Doctor Dashboard metrics API."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload

from app.core.audit import record_audit_event
from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.entities import (
    ActiveLearningRound,
    Dataset,
    ImageRecord,
    LabelClass,
    ModelVersion,
    Project,
    ReviewAssignment,
    Role,
    User,
)
from app.schemas.schemas import LabelClassOut, ProjectCreate, ProjectOut, ProjectUpdate
from app.services.workflow_service import compute_project_cost_report

router = APIRouter(prefix="/projects", tags=["Projects"])


def _project_to_out(p: Project) -> ProjectOut:
    return ProjectOut(
        id=p.id,
        name=p.name,
        description=p.description,
        modality=p.modality,
        task_type=p.task_type,
        initial_label_percent=p.initial_label_percent,
        val_split_ratio=p.val_split_ratio,
        test_split_ratio=p.test_split_ratio,
        active_strategy=p.active_strategy,
        uncertainty_method=p.uncertainty_method,
        diversity_metric=p.diversity_metric,
        qbc_method=p.qbc_method,
        weight_alpha=p.weight_alpha,
        weight_beta=p.weight_beta,
        weight_gamma=p.weight_gamma,
        adaptive_weights_enabled=p.adaptive_weights_enabled,
        default_backbone=p.default_backbone,
        query_batch_size=p.query_batch_size,
        annotation_budget=p.annotation_budget,
        target_val_f1=p.target_val_f1,
        doctor_hourly_rate_inr=p.doctor_hourly_rate_inr,
        assumed_manual_sec_per_img=p.assumed_manual_sec_per_img,
        compute_cost_per_hour_inr=p.compute_cost_per_hour_inr,
        currency=p.currency,
        created_by_id=p.created_by_id,
        created_at=p.created_at,
        label_classes=[
            LabelClassOut(
                id=c.id,
                name=c.name,
                color_hex=c.color_hex,
                description=c.description,
                sort_order=c.sort_order,
            )
            for c in p.label_classes
        ],
    )


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(
    payload: ProjectCreate,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = Project(
        name=payload.name.strip(),
        description=payload.description.strip(),
        modality=payload.modality,
        task_type=payload.task_type,
        initial_label_percent=payload.initial_label_percent,
        val_split_ratio=payload.val_split_ratio,
        test_split_ratio=payload.test_split_ratio,
        active_strategy=payload.active_strategy,
        uncertainty_method=payload.uncertainty_method,
        diversity_metric=payload.diversity_metric,
        qbc_method=payload.qbc_method,
        weight_alpha=payload.weight_alpha,
        weight_beta=payload.weight_beta,
        weight_gamma=payload.weight_gamma,
        adaptive_weights_enabled=payload.adaptive_weights_enabled,
        default_backbone=payload.default_backbone,
        query_batch_size=payload.query_batch_size,
        annotation_budget=payload.annotation_budget,
        target_val_f1=payload.target_val_f1,
        doctor_hourly_rate_inr=payload.doctor_hourly_rate_inr,
        assumed_manual_sec_per_img=payload.assumed_manual_sec_per_img,
        compute_cost_per_hour_inr=payload.compute_cost_per_hour_inr,
        created_by_id=admin.id,
    )
    db.add(project)
    db.flush()

    for idx, cls in enumerate(payload.classes):
        db.add(
            LabelClass(
                project_id=project.id,
                name=cls.name.strip(),
                color_hex=cls.color_hex,
                description=cls.description,
                sort_order=idx,
            )
        )

    # Auto-assign active doctors so newly created projects appear in doctor dashboards
    doctor_role = db.query(Role).filter(Role.name == "doctor").first()
    if doctor_role:
        doctors = db.query(User).filter(User.role_id == doctor_role.id, User.is_active.is_(True)).all()
        for doc in doctors:
            db.add(ReviewAssignment(project_id=project.id, doctor_id=doc.id))

    record_audit_event(
        db,
        user_id=admin.id,
        action="project_created",
        resource_type="project",
        resource_id=project.id,
        details={"name": project.name, "strategy": project.active_strategy},
    )
    db.commit()
    db.refresh(project)
    project = (
        db.query(Project)
        .options(joinedload(Project.label_classes))
        .filter(Project.id == project.id)
        .first()
    )
    return _project_to_out(project)


@router.get("", response_model=list[ProjectOut])
def list_projects(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    role_name = current_user.role.name.lower() if current_user.role else ""
    query = db.query(Project).options(joinedload(Project.label_classes))
    if role_name == "doctor":
        assigned_ids = [
            row[0]
            for row in db.query(ReviewAssignment.project_id)
            .filter(ReviewAssignment.doctor_id == current_user.id)
            .all()
        ]
        if assigned_ids:
            query = query.filter(Project.id.in_(assigned_ids))
    projects = query.order_by(Project.id.desc()).all()
    return [_project_to_out(p) for p in projects]


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(
    project_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = (
        db.query(Project)
        .options(joinedload(Project.label_classes))
        .filter(Project.id == project_id)
        .first()
    )
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return _project_to_out(project)


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(
    project_id: int,
    payload: ProjectUpdate,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = (
        db.query(Project)
        .options(joinedload(Project.label_classes))
        .filter(Project.id == project_id)
        .first()
    )
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    updates = payload.model_dump(exclude_unset=True)
    for k, v in updates.items():
        setattr(project, k, v)

    if project.active_strategy in ("hybrid", "adaptive_hybrid"):
        total = project.weight_alpha + project.weight_beta + project.weight_gamma
        if abs(total - 1.0) > 1e-2:
            raise HTTPException(
                status_code=422,
                detail=f"Hybrid weights must sum to 1.0 (got {total:.3f}).",
            )

    record_audit_event(
        db,
        user_id=admin.id,
        action="project_updated",
        resource_type="project",
        resource_id=project.id,
        details={"updated_fields": list(updates.keys())},
    )
    db.commit()
    db.refresh(project)
    return _project_to_out(project)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    db.delete(project)
    record_audit_event(
        db,
        user_id=admin.id,
        action="project_deleted",
        resource_type="project",
        resource_id=project_id,
    )
    db.commit()


@router.post("/{project_id}/assignments/{doctor_id}")
def assign_doctor_to_project(
    project_id: int,
    doctor_id: int,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    project = db.query(Project).filter(Project.id == project_id).first()
    doc = db.query(User).options(joinedload(User.role)).filter(User.id == doctor_id).first()
    if not project or not doc:
        raise HTTPException(status_code=404, detail="Project or doctor not found.")
    existing = (
        db.query(ReviewAssignment)
        .filter(ReviewAssignment.project_id == project_id, ReviewAssignment.doctor_id == doctor_id)
        .first()
    )
    if existing is None:
        db.add(ReviewAssignment(project_id=project_id, doctor_id=doctor_id))
        record_audit_event(
            db,
            user_id=admin.id,
            action="doctor_assigned",
            resource_type="project",
            resource_id=project_id,
            details={"doctor_id": doctor_id},
        )
        db.commit()
    return {"status": "assigned", "project_id": project_id, "doctor_id": doctor_id}


@router.get("/{project_id}/assignments")
def list_project_assignments(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(ReviewAssignment)
        .options(joinedload(ReviewAssignment.doctor))
        .filter(ReviewAssignment.project_id == project_id)
        .all()
    )
    return [
        {
            "doctor_id": r.doctor_id,
            "full_name": r.doctor.full_name,
            "email": r.doctor.email,
            "specialty": r.doctor.specialty,
            "assigned_at": r.assigned_at,
        }
        for r in rows
    ]


@router.get("/{project_id}/dashboard")
def get_project_dashboard(
    project_id: int,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Real database-backed Admin & Research dashboard summary."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    total_datasets = db.query(Dataset).filter(Dataset.project_id == project_id).count()
    images = db.query(ImageRecord).filter(ImageRecord.project_id == project_id).all()
    total_images = len(images)
    train_pool_count = sum(1 for i in images if i.split_group == "train_pool")
    val_count = sum(1 for i in images if i.split_group == "val")
    test_count = sum(1 for i in images if i.split_group == "test")

    doctor_annotated = sum(
        1 for i in images if i.annotation_status in ("doctor_verified", "doctor_corrected")
    )
    ai_predicted = sum(1 for i in images if i.annotation_status == "ai_predicted")
    pending_reviews = sum(
        1 for i in images if i.annotation_status in ("awaiting_review", "awaiting_initial_label")
    )
    unlabeled = sum(1 for i in images if i.annotation_status == "unlabeled")

    completed_pct = round(100.0 * doctor_annotated / float(train_pool_count), 2) if train_pool_count > 0 else 0.0
    rounds_count = db.query(ActiveLearningRound).filter(ActiveLearningRound.project_id == project_id).count()
    active_model = (
        db.query(ModelVersion)
        .filter(ModelVersion.project_id == project_id, ModelVersion.is_active.is_(True))
        .order_by(ModelVersion.id.desc())
        .first()
    )
    cost_report = compute_project_cost_report(db, project)

    return {
        "project_id": project_id,
        "total_datasets": total_datasets,
        "total_images": total_images,
        "split_counts": {
            "train_pool": train_pool_count,
            "val": val_count,
            "test": test_count,
        },
        "doctor_annotated_images": doctor_annotated,
        "ai_predicted_images": ai_predicted,
        "pending_doctor_reviews": pending_reviews,
        "unlabeled_images": unlabeled,
        "completed_annotation_percentage": completed_pct,
        "active_learning_rounds": rounds_count,
        "current_model": {
            "version_tag": active_model.version_tag if active_model else None,
            "backbone": active_model.backbone if active_model else None,
            "val_accuracy": active_model.val_accuracy if active_model else None,
            "val_macro_f1": active_model.val_macro_f1 if active_model else None,
            "test_accuracy": active_model.test_accuracy if active_model else None,
            "test_macro_f1": active_model.test_macro_f1 if active_model else None,
        },
        "estimated_cost_savings_inr": cost_report["estimated_cost_savings"],
        "estimated_cost_savings_percent": cost_report["estimated_cost_savings_percent"],
        "labeling_effort_reduction_percent": cost_report["labeling_effort_reduction_percent"],
    }


@router.get("/global/summary")
def get_global_summary(
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Cross-project real database counts for the main admin overview."""
    total_projects = db.query(Project).count()
    total_datasets = db.query(Dataset).count()
    total_images = db.query(ImageRecord).count()
    doctor_annotated = (
        db.query(ImageRecord)
        .filter(ImageRecord.annotation_status.in_(["doctor_verified", "doctor_corrected"]))
        .count()
    )
    pending_reviews = (
        db.query(ImageRecord)
        .filter(ImageRecord.annotation_status.in_(["awaiting_review", "awaiting_initial_label"]))
        .count()
    )
    ai_predicted = (
        db.query(ImageRecord).filter(ImageRecord.annotation_status == "ai_predicted").count()
    )
    unlabeled = db.query(ImageRecord).filter(ImageRecord.annotation_status == "unlabeled").count()
    total_rounds = db.query(ActiveLearningRound).count()
    latest_model = db.query(ModelVersion).order_by(ModelVersion.id.desc()).first()

    return {
        "total_projects": total_projects,
        "total_datasets": total_datasets,
        "total_images": total_images,
        "doctor_annotated_images": doctor_annotated,
        "ai_predicted_images": ai_predicted,
        "pending_doctor_reviews": pending_reviews,
        "unlabeled_images": unlabeled,
        "active_learning_rounds": total_rounds,
        "latest_model_version": latest_model.version_tag if latest_model else None,
        "latest_model_f1": latest_model.val_macro_f1 if latest_model else None,
    }
