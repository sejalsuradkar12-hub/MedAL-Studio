# MedAL Studio REST API Reference

Base URL: `http://localhost:8000/api/v1` (interactive Swagger UI at `http://localhost:8000/docs`).

## Key Endpoints
- **Auth & Users:** `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me`, `GET /auth/users`, `PATCH /auth/users/{user_id}`
- **Projects:** `POST /projects`, `GET /projects`, `GET /projects/{id}`, `PATCH /projects/{id}`, `DELETE /projects/{id}`, `GET /projects/{id}/dashboard`, `POST /projects/{id}/assignments/{doctor_id}`
- **Datasets & Images:** `POST /projects/{id}/datasets/upload`, `POST /projects/{id}/datasets/load-sample`, `GET /projects/{id}/datasets`, `GET /datasets/{id}/stats`, `GET /projects/{id}/images`, `GET /images/{id}`, `GET /images/{id}/file`
- **Annotations:** `GET /projects/{id}/queue`, `POST /images/{id}/annotate`, `GET /images/{id}/history`, `GET /projects/{id}/annotations/history`
- **Training & Active Learning:** `POST /projects/{id}/initial-pool`, `POST /projects/{id}/train`, `GET /projects/{id}/training-runs`, `GET /projects/{id}/models`, `POST /projects/{id}/predict`, `POST /projects/{id}/active-learning/query`, `GET /projects/{id}/active-learning/rounds`, `GET /active-learning/rounds/{round_id}/scores`
- **Extensions:** `POST /projects/{id}/extensions/pseudo-label`, `POST /projects/{id}/extensions/graph-propagate`
- **Analytics & Experiments:** `GET /projects/{id}/analytics/overview`, `GET /projects/{id}/analytics/cost`, `POST /projects/{id}/analytics/cost/estimate`, `GET /projects/{id}/analytics/export`, `POST /projects/{id}/experiments`, `GET /projects/{id}/experiments`, `GET /jobs/{job_uuid}`, `GET /audit-logs`
