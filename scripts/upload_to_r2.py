#!/usr/bin/env python3
"""
Uploads the generated dist/ tree to a Cloudflare R2 bucket via S3-compatible API
with CDN-friendly Cache-Control headers.
"""

import argparse
import mimetypes
import os
import boto3
from botocore.config import Config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist-dir", default="dist")
    args = parser.parse_args()

    account_id = os.environ["R2_ACCOUNT_ID"].strip()
    access_key = os.environ["R2_ACCESS_KEY_ID"].strip()
    secret_key = os.environ["R2_SECRET_ACCESS_KEY"].strip()
    bucket = os.environ["R2_BUCKET"].strip()

    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )

    uploaded = 0
    for root, _, files in os.walk(args.dist_dir):
        for fn in sorted(files):
            full_path = os.path.join(root, fn)
            rel_key = os.path.relpath(full_path, args.dist_dir).replace("\\", "/")
            ctype, _ = mimetypes.guess_type(fn)
            if fn.endswith(".json"):
                ctype = "application/json; charset=utf-8"
            elif fn.endswith(".html"):
                ctype = "text/html; charset=utf-8"
            cache_ctl = "public, max-age=900" if fn == "meta.json" else "public, max-age=3600"
            with open(full_path, "rb") as f:
                s3.put_object(
                    Bucket=bucket,
                    Key=rel_key,
                    Body=f.read(),
                    ContentType=ctype or "application/octet-stream",
                    CacheControl=cache_ctl,
                )
            uploaded += 1

    print(f"Uploaded {uploaded} files to Cloudflare R2 bucket '{bucket}'.")


if __name__ == "__main__":
    main()
