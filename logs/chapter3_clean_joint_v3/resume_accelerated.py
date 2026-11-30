"""Fixed-step recomputation policy for pilot and formal reproducibility."""
import os,sys,inspect
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
from scripts.train_light_abc_vpr import read,write
from scripts.train_clean_joint_v3 import OUT
import torch.utils.checkpoint as checkpoint_module


def main():
    policy=read(OUT/"speed_policy.json")
    profile=read(OUT/"speed_profile.json")["results"]["no_checkpoint"]
    assert profile["gradient_exact"] and profile["ab_exact"] and profile["abc_exact"]
    original=checkpoint_module.checkpoint
    def accelerated(function,*args,**kwargs):
        step=inspect.currentframe().f_back.f_locals.get("step")
        assert isinstance(step,int),"Unexpected checkpoint caller"
        if step>policy["keep_checkpoint_through_step"]:
            assert kwargs=={"use_reentrant":False}
            return function(*args)
        return original(function,*args,**kwargs)
    checkpoint_module.checkpoint=accelerated
    from scripts.run_clean_joint_v3 import main as pipeline
    pipeline()

if __name__=="__main__":main()