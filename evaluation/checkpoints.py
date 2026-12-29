"""Verify the frozen inputs and download only the model artefacts for this service."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def save_rows(path, records):
    with path.open("x") as stream:
        for record in records:
            print(json.dumps(record, sort_keys=True, ensure_ascii=False), file=stream)


def prepare(parser):
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache"/"it-assistant"/"thesis-v2")
    parser.add_argument("--out", type=Path, help="new directory for generated files")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="use only previously downloaded weights")
    args = parser.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12 without -O.")
    cache = args.cache.expanduser().resolve()
    if cache.is_relative_to(HERE):
        parser.error("Keep the cache outside evaluation.")
    if not args.download_only:
        if not args.out:
            parser.error("Set --out to a new directory.")
        args.out = args.out.expanduser().resolve()
        if args.out.exists() or args.out.is_relative_to(HERE) or args.out.is_relative_to(cache):
            parser.error("Choose a new output directory outside evaluation and the cache.")
    for row in (HERE/"SHA256SUMS").read_text().splitlines():
        checksum, name = row.split("  ", 1)
        if name.startswith(("holdout/predictions/", "holdout/results/", "answers/evidence/")):
            continue
        if digest(HERE/name) != checksum:
            sys.exit(f"Input mismatch: {name}")
    manifest = json.loads((HERE/"checkpoints.json").read_text())
    folder = cache/manifest["repository"].split("/")[-1]
    url = "https://github.com/{repository}/releases/download/{tag}/".format(**manifest)
    for name, row in manifest["files"].items():
        target = folder/name
        if target.exists():
            if digest(target) != row["sha256"]:
                sys.exit(f"Checkpoint mismatch: {target}. Choose a clean cache.")
            continue
        if row["asset"] and args.offline:
            sys.exit(f"Missing checkpoint: {target}. Download it first.")
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            part = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                    part = Path(out.name)
                    src = (urlopen(url+row["asset"], timeout=120) if row["asset"]
                           else (HERE/"config"/name).open("rb"))
                    with src:
                        shutil.copyfileobj(src, out, length=1024**2)
                if part.stat().st_size != row["bytes"] or digest(part) != row["sha256"]:
                    raise ValueError(f"Incorrect size or checksum for {name}")
                part.replace(target)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                if part:
                    part.unlink(missing_ok=True)
    print("Verified project weights in", folder, flush=True)
    args.cache = folder
    if not args.download_only:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out/"checkpoints.json", manifest)
    return args
