"""Download the ISU-Challenge dataset from Hugging Face (resumable; retries on timeouts).

base (branch main, 1,060 scenes) -> Raw Dataset Collection/V0/base/
extended (5,000 scenes)          -> Raw Dataset Collection/V0/extended/
Depth EXR is skipped unless --with-exr. Token is read from HF.env (never printed).

  python Scripts/download_data.py                         # everything, both versions
  python Scripts/download_data.py --which extended --only labels scene_manifest.json
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
try:  # use the OS certificate store (local antivirus/proxy re-signs TLS)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "ISU-Test/isu-challenge-dataset"
REVISIONS = {"base": "main", "extended": "extended"}


def token():
    for line in (ROOT / "HF.env").read_text().splitlines():
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", nargs="+", default=["base", "extended"], choices=list(REVISIONS))
    ap.add_argument("--only", nargs="+", help="top-level folders/files to fetch, e.g. labels images real")
    ap.add_argument("--with-exr", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=30)
    a = ap.parse_args()
    ignore = [".DS_Store"] + ([] if a.with_exr else ["depth/exr/*"])
    allow = None if not a.only else [p if "." in p else f"{p}/*" for p in a.only]
    for name in a.which:
        out = ROOT / "Raw Dataset Collection" / "V0" / name
        for attempt in range(1, a.retries + 1):
            try:
                snapshot_download(REPO, repo_type="dataset", revision=REVISIONS[name], local_dir=out,
                                  token=token(), allow_patterns=allow, ignore_patterns=ignore,
                                  max_workers=a.workers)
                print("done", name, flush=True)
                break
            except Exception as e:  # timeouts / connection resets: files already fetched are kept
                print(f"{name} attempt {attempt} failed: {type(e).__name__}; retrying", flush=True)
                time.sleep(10)
