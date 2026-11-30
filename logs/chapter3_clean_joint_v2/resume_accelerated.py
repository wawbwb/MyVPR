"""Source-preserving continuation with verified partial activation recomputation."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import torch.utils.checkpoint as checkpoint_module
from scripts.train_light_abc_vpr import read,write,sha
from scripts.train_clean_joint_v2 import OUT,file_hash

def main():
    profile=read(OUT/"speed_profile.json")
    result=profile["results"]["half_checkpoint"]
    assert result["gradient_exact"] and result["ab_exact"] and result["abc_exact"]
    write(OUT/"speed_adjustment.json",dict(
        resume_step=profile["step"],
        encoding_chunk_images=8,metric_batch_images=64,
        recomputation="first4 chunks keep activations; last4 chunks checkpoint",
        gradient_max_error=result["gradient_max_error"],
        evidence_sha256=sha(OUT/"speed_profile.json"),
        original_contract_sha256=sha(OUT/"contract.json"),
        wrapper_sha256=sha(Path(__file__)),
        basis="user requested acceleration using newly available GPU memory",
        applicability="remaining pilot, online pilot and all formal arms"))
    original=checkpoint_module.checkpoint
    calls=0
    def partial(function,*args,**kwargs):
        nonlocal calls
        chunk=calls%8
        calls+=1
        if chunk<4:
            assert kwargs=={"use_reentrant":False}
            return function(*args)
        return original(function,*args,**kwargs)
    checkpoint_module.checkpoint=partial
    from scripts.run_clean_joint_v2 import main as pipeline
    pipeline()

if __name__=="__main__":main()