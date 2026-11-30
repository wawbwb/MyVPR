"""Full streaming SHA256 of protected historical contents (not metadata only)."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/chapter3_light_abc_v4'
PROTECTED = [ROOT/f'logs/chapter3_joint_unified_v{i}' for i in range(1, 5)] + [
    ROOT/'logs/chapter3_light_abc_v1', ROOT/'.cache/boq_official_v1',
    ROOT/'src/models/light_abc_vpr.py', ROOT/'scripts/train_light_abc_vpr.py',
    ROOT/'scripts/run_light_abc_vpr.py', ROOT/'scripts/report_light_abc_vpr.py',
    Path('/home/wt/.cache/torch/hub/facebookresearch_dinov2_main')]


PROTECTED += [ROOT/'logs/chapter3_light_abc_v2'] + [ROOT/name for name in ('src/models/light_abc_v2.py', 'scripts/train_light_abc_v2.py', 'scripts/run_light_abc_v2.py', 'scripts/report_light_abc_v2.py', 'scripts/check_light_abc_v2.py', 'scripts/audit_light_abc_v2.py')]

PROTECTED += [ROOT/'logs/chapter3_light_abc_v3'] + [ROOT/name for name in ('src/models/light_abc_v3.py', 'scripts/train_light_abc_v3.py', 'scripts/run_light_abc_v3.py', 'scripts/report_light_abc_v3.py', 'scripts/check_light_abc_v3.py', 'scripts/check_light_abc_v3_galleries.py', 'scripts/audit_light_abc_v3.py')]

def inventory(content=True):
    files = sorted(set(p for root in PROTECTED for p in (root.rglob('*') if root.is_dir() else [root]) if p.is_file()))
    result = {}; started = time.time(); processed = 0
    for index, path in enumerate(files):
        stat = path.stat(); key = str(path)
        record = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        if content:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024**2), b''): digest.update(block)
            record['sha256'] = digest.hexdigest()
        result[key] = record; processed += stat.st_size
        if content and (stat.st_size > 1024**3 or index % 200 == 0):
            print(f'audit {index+1}/{len(files)} {processed/1024**3:.1f} GiB {time.time()-started:.1f}s', flush=True)
    return result


def check_metadata():
    before = json.loads((OUT/'history_before.json').read_text())['files']
    current = inventory(False)
    assert set(before) == set(current), 'Historical file inventory changed'
    assert all({k: v for k, v in before[name].items() if k != 'sha256'} == current[name] for name in before), 'Historical metadata changed'
    return True


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--label', required=True)
    args = parser.parse_args(); os.chdir(ROOT); OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f'history_{args.label}.json'
    if path.exists():
        assert args.label == 'before', 'Do not overwrite an audit'
        check_metadata(); return
    data = inventory(); canonical = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    payload = dict(files=data, sha256=hashlib.sha256(canonical).hexdigest(), content_sha256=True)
    if args.label != 'before':
        before = json.loads((OUT/'history_before.json').read_text())
        assert payload == before, 'Historical content hash changed'
        payload['matches_before'] = True
    path.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    print(f'FULL CONTENT AUDIT {args.label} PASSED: {payload["sha256"]}', flush=True)


if __name__ == '__main__': main()
