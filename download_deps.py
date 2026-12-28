#!/usr/bin/env python3

# PEP 723 metadata
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "nltk",
#   "huggingface-hub"
# ]
# ///

import argparse
import os
import tarfile
import time
import urllib.request
import zipfile
from typing import Union

import nltk
from huggingface_hub import snapshot_download


def get_urls(use_china_mirrors=False) -> list[Union[str, list[str]]]:
    if use_china_mirrors:
        return [
            "http://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_amd64.deb",
            "http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_arm64.deb",
            "https://repo.huaweicloud.com/repository/maven/org/apache/tika/tika-server-standard/3.2.3/tika-server-standard-3.2.3.jar",
            "https://repo.huaweicloud.com/repository/maven/org/apache/tika/tika-server-standard/3.2.3/tika-server-standard-3.2.3.jar.md5",
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
            ["https://registry.npmmirror.com/-/binary/chrome-for-testing/121.0.6167.85/linux64/chrome-linux64.zip", "chrome-linux64-121-0-6167-85"],
            ["https://registry.npmmirror.com/-/binary/chrome-for-testing/121.0.6167.85/linux64/chromedriver-linux64.zip", "chromedriver-linux64-121-0-6167-85"],
            "https://github.com/astral-sh/uv/releases/download/0.9.16/uv-x86_64-unknown-linux-gnu.tar.gz",
            "https://github.com/astral-sh/uv/releases/download/0.9.16/uv-aarch64-unknown-linux-gnu.tar.gz",
        ]
    else:
        return [
            "http://archive.ubuntu.com/ubuntu/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_amd64.deb",
            "http://ports.ubuntu.com/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_arm64.deb",
            "https://repo1.maven.org/maven2/org/apache/tika/tika-server-standard/3.2.3/tika-server-standard-3.2.3.jar",
            "https://repo1.maven.org/maven2/org/apache/tika/tika-server-standard/3.2.3/tika-server-standard-3.2.3.jar.md5",
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
            ["https://storage.googleapis.com/chrome-for-testing-public/121.0.6167.85/linux64/chrome-linux64.zip", "chrome-linux64-121-0-6167-85"],
            ["https://storage.googleapis.com/chrome-for-testing-public/121.0.6167.85/linux64/chromedriver-linux64.zip", "chromedriver-linux64-121-0-6167-85"],
            "https://github.com/astral-sh/uv/releases/download/0.9.16/uv-x86_64-unknown-linux-gnu.tar.gz",
            "https://github.com/astral-sh/uv/releases/download/0.9.16/uv-aarch64-unknown-linux-gnu.tar.gz",
        ]


repos = [
    "InfiniFlow/text_concat_xgb_v1.0",
    "InfiniFlow/deepdoc",
]


def download_model(repository_id):
    local_directory = os.path.abspath(os.path.join("huggingface.co", repository_id))
    os.makedirs(local_directory, exist_ok=True)
    last_error = None
    for attempt in range(1, 4):
        try:
            snapshot_download(repo_id=repository_id, local_dir=local_directory)
            return
        except Exception as exc:
            last_error = exc
            print(f"Model download failed for {repository_id} (attempt {attempt}/3): {exc}")
            if attempt < 3:
                time.sleep(10 * attempt)
    raise RuntimeError(f"Failed to download model {repository_id}: {last_error}")


def _download_once(url, filename):
    temp_name = filename + ".part"
    try:
        urllib.request.urlretrieve(url, temp_name)
        if not os.path.exists(temp_name) or os.path.getsize(temp_name) == 0:
            raise RuntimeError(f"Downloaded file is empty: {filename}")
        os.replace(temp_name, filename)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)


def download_file(url, filename, retries=3):
    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        print(f"Using existing {filename} ({os.path.getsize(filename)} bytes)")
        return
    last_error = None
    for attempt in range(1, retries + 1):
        print(f"Downloading {filename} from {url} (attempt {attempt}/{retries})...")
        try:
            _download_once(url, filename)
            print(f"Downloaded {filename} ({os.path.getsize(filename)} bytes)")
            return
        except Exception as exc:
            last_error = exc
            print(f"Download failed for {filename}: {exc}")
            if attempt < retries:
                time.sleep(5 * attempt)
    raise RuntimeError(f"Failed to download {filename} from {url}: {last_error}")


def verify_file(filename):
    if not os.path.exists(filename) or os.path.getsize(filename) == 0:
        raise RuntimeError(f"Missing or empty dependency: {filename}")
    if zipfile.is_zipfile(filename):
        with zipfile.ZipFile(filename) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupted zip archive {filename}: {bad}")
    elif filename.endswith((".tar.gz", ".tgz")):
        with tarfile.open(filename, "r:gz") as archive:
            if not archive.getmembers():
                raise RuntimeError(f"Empty archive: {filename}")
    print(f"Verified {filename} ({os.path.getsize(filename)} bytes)")


def verify_models():
    for repo_id in repos:
        local_directory = os.path.abspath(os.path.join("huggingface.co", repo_id))
        has_file = os.path.isdir(local_directory) and any(
            files for _, _, files in os.walk(local_directory)
        )
        if not has_file:
            raise RuntimeError(f"Missing or empty model directory: {local_directory}")
        print(f"Verified model directory {local_directory}")

    nltk_root = os.path.abspath("nltk_data")
    for data in ["wordnet", "punkt", "punkt_tab"]:
        found = False
        for root, _, files in os.walk(nltk_root):
            directory = os.path.join(root, data)
            if os.path.isdir(directory) and any(
                nested_files for _, _, nested_files in os.walk(directory)
            ):
                found = True
                break

            archive_path = directory + ".zip"
            if os.path.isfile(archive_path) and os.path.getsize(archive_path) > 0:
                try:
                    with zipfile.ZipFile(archive_path) as archive:
                        found = bool(archive.namelist()) and archive.testzip() is None
                except zipfile.BadZipFile:
                    found = False
                if found:
                    break
        if not found:
            raise RuntimeError(f"Missing nltk data: {data}")
        print(f"Verified nltk data {data}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download dependencies with optional China mirror support")
    parser.add_argument("--china-mirrors", action="store_true", help="Use China-accessible mirrors for downloads")
    args = parser.parse_args()

    urls = get_urls(args.china_mirrors)

    filenames = []
    for url in urls:
        download_url = url[0] if isinstance(url, list) else url
        filename = url[1] if isinstance(url, list) else url.split("/")[-1]
        download_file(download_url, filename)
        filenames.append(filename)

    local_dir = os.path.abspath("nltk_data")
    for data in ["wordnet", "punkt", "punkt_tab"]:
        print(f"Downloading nltk {data}...")
        if not nltk.download(data, download_dir=local_dir):
            raise RuntimeError(f"Failed to download nltk data: {data}")

    for repo_id in repos:
        print(f"Downloading huggingface repo {repo_id}...")
        download_model(repo_id)

    for filename in filenames:
        verify_file(filename)
    verify_models()
    print("All dependencies downloaded and verified.")
