"""Archive pre-pilot engineering attempt while aligning frozen tail statistics."""
from pathlib import Path
import json
import os
import signal
import time
ROOT = Path('/home/wt/workspace/OpenVPRLab/logs/chapter3_light_abc_v3').resolve()
assert json.loads((ROOT/'status.json').read_text())['phase'] == 'smoke'
assert not (ROOT/'pilot').exists(), 'Must not revise a contract after pilot training begins'
for pid, expected in [(3992829, 'scripts/run_light_abc_v3.py'), (3994004, 'scripts/audit_light_abc_v3.py')]:
    path = Path(f'/proc/{pid}/cmdline')
    assert expected.encode() in path.read_bytes().split(b'\x00')
    os.kill(pid, signal.SIGTERM)
    for _ in range(30):
        try:
            state = Path(f'/proc/{pid}/stat').read_text().split()[2]
        except FileNotFoundError:
            break
        if state == 'Z': break
        time.sleep(.1)
    else: raise RuntimeError('Own process has not stopped')
dest = ROOT/'attempts/pre_b_metric_alignment'
dest.mkdir(parents=True, exist_ok=False)
names = ['contract.json', 'source', 'smoke', 'status.json', 'acceptance.json', 'review.md', 'checked_analysis.md',
         'preflight_checks.json', 'preflight.log', 'gsv_protocol_unit.json', 'failure.json', 'launcher.log', 'history_after_smoke.json']
for name in names:
    path = ROOT/name
    if path.exists():
        assert path.resolve().is_relative_to(ROOT) and (dest/name).resolve().is_relative_to(ROOT)
        path.rename(dest/name)
note = dict(before_any_pilot=True, archive=str(dest),
    changes=['worst10 fixed frozenBoQ154 indices; own candidate tail is separate diagnostic',
             'KL ratio reports exact scaled-norm/reference-norm, zero reference handled explicitly'],
    model_optimizer_schedule_unchanged=True, original_history_baseline_reused=True)
(ROOT/'pre_pilot_alignment.json').write_text(json.dumps(note, indent=2)+'\n')
print(json.dumps(note, indent=2))
