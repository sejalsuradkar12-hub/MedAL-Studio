"""Storage abstraction supporting local filesystem and optional S3/MinIO."""

from __future__ import annotations

from pathlib import Path
import boto3

from app.core.config import get_settings


class StorageManager:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.backend = self.settings.STORAGE_BACKEND.lower().strip()
        self.root = self.settings.storage_root
        self._s3 = None
        if self.backend == "s3":
            self._s3 = boto3.client(
                "s3",
                endpoint_url=self.settings.S3_ENDPOINT_URL,
                aws_access_key_id=self.settings.S3_ACCESS_KEY,
                aws_secret_access_key=self.settings.S3_SECRET_KEY,
            )

    def save_bytes(self, relative_key: str, content: bytes) -> str:
        clean_key = relative_key.lstrip("/\\").replace("\\", "/")
        local_path = self.root / clean_key
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(content)

        if self._s3 is not None:
            self._s3.put_object(
                Bucket=self.settings.S3_BUCKET_NAME,
                Key=clean_key,
                Body=content,
            )
        return str(local_path)

    def resolve_local_path(self, stored_path: str) -> Path:
        p = Path(stored_path)
        if p.is_absolute():
            return p
        return self.root / p


storage_manager = StorageManager()
