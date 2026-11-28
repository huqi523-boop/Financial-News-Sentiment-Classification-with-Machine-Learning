"""Stage 1: download the raw files.

Two safeguards exist because both failures were actually observed while
building this experiment:

* huggingface.co times out on some networks, so the hf-mirror.com mirror is
  tried first and every endpoint is probed with a one-byte range request
  before a full download starts.
* a truncated download still "exists", which would silently poison every
  later stage, so each file is checked against a known SHA256 and size.

The module is idempotent: a file that is already present and valid is kept.
"""
from __future__ import annotations

import hashlib
import sys
import time
import urllib.request
from pathlib import Path

# Allow `python data\download.py` in addition to `python -m data.download`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RAW_DIR

USER_AGENT = "financial-sentiment-course/1.0"
ATTEMPTS = 3
PROBE_TIMEOUT = 10
READ_TIMEOUT = 120

TWITTER_FILES = {
    "train": (
        "https://huggingface.co/datasets/zeroshot/"
        "twitter-financial-news-sentiment/resolve/main/sent_train.csv"
    ),
    "validation": (
        "https://huggingface.co/datasets/zeroshot/"
        "twitter-financial-news-sentiment/resolve/main/sent_valid.csv"
    ),
}
PHRASEBANK_URL = (
    "https://huggingface.co/datasets/takala/financial_phrasebank/"
    "resolve/main/data/FinancialPhraseBank-v1.0.zip"
)

# local file name -> (sha256, size in bytes)
CHECKSUMS: dict[str, tuple[str, int]] = {
    "train.csv": (
        "71AA99D0D37FECED03C999EC23B5B25302C92F39D69B6ACB0A37AA076C5420E8",
        858_645,
    ),
    "validation.csv": (
        "31EA8274C98B52212DAA68F2FB962811BF1913C1EFE51B99765C8E2311806DE6",
        217_378,
    ),
    "FinancialPhraseBank-v1.0.zip": (
        "0E1A06C4900FDAE46091D031068601E3773BA067C7CECB5B0DA1DCBA5CE989A6",
        681_890,
    ),
}


def _candidates(url: str) -> list[str]:
    """Mirror first, official host second. Non-HF URLs are used as-is."""
    mirrored = url.replace("https://huggingface.co", "https://hf-mirror.com")
    return [mirrored, url] if mirrored != url else [url]


def _probe(url: str) -> None:
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    )
    with urllib.request.urlopen(request, timeout=PROBE_TIMEOUT) as response:
        response.read(1)


def download_file(url: str, destination: Path) -> None:
    """Fetch `url` to `destination` atomically, with retries and a mirror fallback."""
    if destination.exists():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for candidate in _candidates(url):
        host = candidate.split("/")[2]
        try:
            _probe(candidate)
        except Exception as error:
            last_error = error
            print(f"  {host} unreachable: {error}")
            continue

        for attempt in range(1, ATTEMPTS + 1):
            partial = destination.with_name(destination.name + ".part")
            try:
                print(f"Downloading {destination.name} from {host} (attempt {attempt}) ...")
                request = urllib.request.Request(
                    candidate, headers={"User-Agent": USER_AGENT}
                )
                with urllib.request.urlopen(request, timeout=READ_TIMEOUT) as response:
                    partial.write_bytes(response.read())
                partial.replace(destination)
                return
            except Exception as error:
                last_error = error
                partial.unlink(missing_ok=True)
                print(f"  attempt {attempt} failed: {error}")
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"all endpoints failed for {destination.name}") from last_error


def verify_file(path: Path) -> None:
    """Delete and raise if the file does not match its recorded checksum."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    size = path.stat().st_size
    expected_digest, expected_size = CHECKSUMS[path.name]
    if digest != expected_digest or size != expected_size:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{path.name} failed verification: {digest} ({size} bytes); "
            "the bad file was deleted, run again to re-download"
        )


def ensure_twitter_raw() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for split, url in TWITTER_FILES.items():
        path = RAW_DIR / f"{split}.csv"
        download_file(url, path)
        verify_file(path)
        paths[split] = path
    return paths


def ensure_phrasebank_zip() -> Path:
    path = RAW_DIR / "FinancialPhraseBank-v1.0.zip"
    download_file(PHRASEBANK_URL, path)
    verify_file(path)
    return path


if __name__ == "__main__":
    ensure_twitter_raw()
    ensure_phrasebank_zip()
    print(f"raw files ready in {RAW_DIR}")