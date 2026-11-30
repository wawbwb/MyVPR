"""Metadata-only prerequisite tests. Does not import torch or use GPU."""
import json,sys,tempfile
from pathlib import Path
from queue_launch import predecessor_complete,EXPECTED,DATA

def run():
    with tempfile.TemporaryDirectory(prefix='salad_queue_test_') as temp:
        root=Path(temp)
        def write(path,value):
            path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
        write(root/'status.json',dict(phase='training'))
        assert not predecessor_complete(root)[0]
        write(root/'status.json',dict(phase='complete'))
        assert not predecessor_complete(root)[0]
        write(root/'scope_completion.json',dict(completed=EXPECTED,skipped=[]))
        (root/'final_report.md').touch()
        for arm in EXPECTED:
            write(root/arm/'complete.json',dict(steps=2000))
            (root/arm/'final.pt').touch()
            for ds,n in DATA.items():
                p=root/arm/(ds+'_322.json');write(p,dict(queries=n,dimension=768,counts=[0,0,0]))
                p.with_suffix('.npz').touch()
        assert predecessor_complete(root)[0]
        write(root/'arm_abc_full/msls-val_322.json',dict(queries=739,dimension=768,counts=[0,0,0]))
        assert not predecessor_complete(root)[0]
        write(root/'status.json',dict(phase='failed'))
        assert not predecessor_complete(root)[0]
        write(root/'status.json',dict(phase='ended_by_user'))
        assert not predecessor_complete(root)[0]
    assert 'torch' not in sys.modules,'Queue tests must not initialize a GPU library'
    print('QUEUE_TEST_PASSED: training/missing/incomplete/failed/stopped blocked; full5+15 metadata accepted; no torch import',flush=True)

if __name__=='__main__':run()
