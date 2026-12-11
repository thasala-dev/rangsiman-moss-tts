"""Upload a release folder to https://huggingface.co/thasaladev/rangsiman-moss-tts.

Dry run by default (lists what would be uploaded). Publishing is outward-facing:
run with --yes only after the owner approves the exact release.

    .venv/bin/python scripts/publish_hf.py release/ [--yes]
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO_ID = "thasaladev/rangsiman-moss-tts"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--yes", action="store_true", help="actually upload")
    ap.add_argument("--private", action="store_true", help="create the repo as private (if it does not exist)")
    ap.add_argument("--message", default="Release Rangsiman MOSS TTS")
    a = ap.parse_args()
    files = sorted(p for p in Path(a.folder).rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files) / 1e6
    for p in files:
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to(a.folder)}")
    print(f"{len(files)} files, {total:.1f} MB -> {a.repo}")
    if not a.yes:
        print("dry run: nothing uploaded (pass --yes to publish)")
        return
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="model", exist_ok=True, private=a.private)
    api.upload_folder(folder_path=a.folder, repo_id=a.repo, repo_type="model", commit_message=a.message)
    print(f"uploaded: https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
