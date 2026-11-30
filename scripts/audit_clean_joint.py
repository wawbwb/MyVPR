"""Read-only file inventory and streaming content validation for clean joint v1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs/chapter3_clean_joint_v1"


def inventory():
    roots = [p for p in (ROOT / "logs").iterdir() if p != OUT]
    roots += [ROOT / ".cache/boq_official_v1", Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"]
    files = set()
    for root in roots:
        files.update(p for p in (root.rglob("*") if root.is_dir() else [root]) if p.is_file())
    return {str(p): [s.st_size, s.st_mtime_ns, s.st_ctime_ns] for p in sorted(files) for s in [p.stat()]}


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf8")
    tmp.replace(path)


def audit(label):
    folder = OUT / "audit"
    folder.mkdir(parents=True, exist_ok=True)
    baseline = folder / "inventory.json"
    ident = inventory()
    if not baseline.exists():
        assert label == "before"
        save(baseline, ident)
    else:
        assert json.loads(baseline.read_text()) == ident, "Historical file metadata changed"
    result = folder / (label + ".json")
    if result.exists():
        return
    target = folder / "before.json"
    previous = None if label == "before" else json.loads(target.read_text())["files"]
    digests = {}
    size = 0
    last = time.monotonic()
    for name, stats in ident.items():
        with open(name, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if previous is not None:
            assert previous[name] == digest, name
        digests[name] = digest
        size += stats[0]
        if time.monotonic() - last >= 60:
            print(label, len(digests), "/", len(ident), round(size/2**30, 1), "GiB", flush=True)
            last = time.monotonic()
    assert inventory() == ident, "Historical file changed during hashing"
    summary = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    save(result, dict(files=digests, bytes=size, digest=summary, count=len(ident), verified=True))
    print(label, "passed", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=("before","after_smoke","after_pilot","after_formal"))
    audit(parser.parse_args().label)
