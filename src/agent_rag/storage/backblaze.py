import os
from pathlib import Path
from pathlib import PurePosixPath
from typing import Iterator

import boto3
from dotenv import load_dotenv


load_dotenv()


class B2Storage:
    def __init__(self):
        self.endpoint = os.getenv("B2_ENDPOINT")
        self.key_id = os.getenv("B2_KEY_ID")
        self.application_key = os.getenv("B2_APPLICATION_KEY")
        self.region = os.getenv("B2_REGION")
        self.bucket = os.getenv("B2_BUCKET")

        required = {
            "B2_ENDPOINT": self.endpoint,
            "B2_KEY_ID": self.key_id,
            "B2_APPLICATION_KEY": self.application_key,
            "B2_REGION": self.region,
            "B2_BUCKET": self.bucket,
        }

        missing = [key for key, value in required.items() if not value]

        if missing:
            raise ValueError(
                f"Missing B2 environment variables: {', '.join(missing)}"
            )

        self.client = boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            aws_access_key_id=self.key_id,
            aws_secret_access_key=self.application_key,
            region_name=self.region,
        )

    def upload_file(self, local_path: str, object_key: str):
        """Upload a local file to B2."""
        self.client.upload_file(
            str(local_path),
            self.bucket,
            object_key,
        )

    def upload_directory(self, local_directory: str, prefix: str):
        """Upload all files in a directory, preserving its structure."""
        root = Path(local_directory)

        if not root.is_dir():
            raise NotADirectoryError(local_directory)

        for path in root.rglob("*"):
            if not path.is_file():
                continue

            relative_path = path.relative_to(root).as_posix()
            object_key = f"{prefix.rstrip('/')}/{relative_path}"

            self.upload_file(str(path), object_key)
            print(f"Uploaded: {object_key}")

    def read_file(self, object_key: str) -> bytes:
        """Read an entire object directly into memory."""
        response = self.client.get_object(
            Bucket=self.bucket,
            Key=object_key,
        )

        body = response["Body"]

        try:
            return body.read()
        finally:
            body.close()

    def read_stream(self, object_key: str):
        """Return a streaming response body. Caller must close it."""
        response = self.client.get_object(
            Bucket=self.bucket,
            Key=object_key,
        )

        return response["Body"]

    def download_file(self, object_key: str, local_path: str):
        """Download an object to local storage."""
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)

        self.client.download_file(
            self.bucket,
            object_key,
            str(local_path),
        )

    def download_directory(
        self,
        prefix: str,
        local_directory: str,
    ) -> None:
        """Download all objects under a prefix, preserving their paths."""
        normalized_prefix = prefix.strip("/")
        key_prefix = f"{normalized_prefix}/" if normalized_prefix else ""
        root = Path(local_directory).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)

        for obj in self.list_files(key_prefix):
            object_key = obj["Key"]
            if not object_key.startswith(key_prefix):
                continue

            relative_key = object_key[len(key_prefix):]
            if not relative_key:
                continue

            relative_path = PurePosixPath(relative_key)
            if (
                relative_path.is_absolute()
                or "\\" in relative_key
                or not relative_path.parts
                or any(part in {".", ".."} for part in relative_path.parts)
            ):
                raise ValueError(
                    f"Unsafe object key in directory download: {object_key}"
                )

            destination = (root / Path(*relative_path.parts)).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Object key escapes download directory: {object_key}")

            self.download_file(object_key, str(destination))

    def list_files(self, prefix: str = "") -> Iterator[dict]:
        """List objects under a prefix."""
        paginator = self.client.get_paginator("list_objects_v2")

        for page in paginator.paginate(
            Bucket=self.bucket,
            Prefix=prefix,
        ):
            yield from page.get("Contents", [])

    def delete_file(self, object_key: str):
        """Delete an object from B2."""
        self.client.delete_object(
            Bucket=self.bucket,
            Key=object_key,
        )
