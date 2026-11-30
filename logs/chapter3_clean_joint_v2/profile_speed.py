"""Compare recomputation policies on one identical saved training batch."""
import os,sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import torch
from torch.utils.checkpoint import checkpoint
from scripts.train_clean_joint_v2 import configure,banks_open,create,checked_load,OUT
from scripts.train_light_abc_vpr import pack,read,write,tensor_hash
from scripts.clean_joint_v2_mining import ObjectiveV2
from src.models.light_abc_vpr import frozen_readout

def main():
    official=configure();banks,_=banks_open(tensor_hash(official))
    directory=OUT/"pilot/static"
    state=checked_load(directory/"training.pt")
    model,opt=create(official.aggregator,"abc",42)
    weights=state["models"]["s_abc"]
    row=read(ROOT/"logs/chapter3_joint_unified_v3/shared/main_schedule/contract.json")["batches"][state["step"]]
    maps,labels,pos,neg=pack(banks,row["places"],row["size"])
    with torch.no_grad():ref=frozen_readout(official.aggregator,maps[-1])
    obj=ObjectiveV2()
    del state
    results={};baseline=None
    for mode in ("all_checkpoint","half_checkpoint","no_checkpoint"):
        model.load_state_dict(weights);model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            torch.cuda.synchronize();started=time.monotonic()
            parts=[];seconds=[]
            def encode(*inputs):
                out=model(inputs,official.aggregator,True)
                return out["z_ab"],out["z_abc"]
            for i in range(8):
                args=tuple(x[i*8:i*8+8] for x in maps)
                if mode=="all_checkpoint" or (mode=="half_checkpoint" and i>=4):
                    a,c=checkpoint(encode,*args,use_reentrant=False)
                else:a,c=encode(*args)
                parts.append(a);seconds.append(c)
            output=dict(z_ab=torch.cat(parts),z_abc=torch.cat(seconds))
            loss,_=obj(output,ref,labels,pos,neg);loss.backward()
            torch.cuda.synchronize()
            grads={n:p.grad.cpu().clone() for n,p in model.named_parameters()}
            if baseline is None:baseline=(output["z_ab"].detach().cpu(),output["z_abc"].detach().cpu(),grads)
            exact=all(torch.equal(v,baseline[2][k]) for k,v in grads.items())
            results[mode]=dict(seconds=time.monotonic()-started,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
              free_MiB=torch.cuda.mem_get_info()[0]/2**20,
              gradient_exact=exact,gradient_max_error=max((v-baseline[2][k]).abs().max().item() for k,v in grads.items()),
              ab_exact=torch.equal(output["z_ab"].cpu(),baseline[0]),
              abc_exact=torch.equal(output["z_abc"].cpu(),baseline[1]))
            del output,parts,seconds,a,c,loss,grads
        except torch.OutOfMemoryError:
            results[mode]=dict(oom=True)
            break
    write(OUT/"speed_profile.json",dict(step=read(directory/"checkpoint_hash.json")["step"],results=results))
    print(json.dumps(results),flush=True)

if __name__=="__main__":main()