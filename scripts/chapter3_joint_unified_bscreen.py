"""Choose RBRA's learning rate using only frozen GSV regional supervision."""
from copy import deepcopy
from pathlib import Path
import os
import numpy as np
import torch
from torch.nn import functional as F
from scripts import chapter3_joint_unified as u

@torch.no_grad()
def examples(bank,places):
    ids=(np.asarray(places)[:,None]*4+np.arange(4)).ravel()
    grids=[]
    for start in range(0,len(ids),2):
        x=torch.from_numpy(bank[0][-1][ids[start:start+2]].copy()).cuda().float()
        grids.append(u.region_maps(x))
    grids=torch.cat(grids)
    base=torch.from_numpy(bank[1][ids].copy()).cuda()
    labels=torch.as_tensor(np.repeat(places,4),device="cuda")
    coords=bank[2][ids]
    pos,neg=u.masks(labels,coords)
    sim=base@base.T
    pi=sim.masked_fill(~pos,-2.).argmax(1)
    ni=sim.masked_fill(~neg,-2.).argmax(1)
    target=(grids@grids[pi].transpose(1,2)).amax(2)-(grids@grids[ni].transpose(1,2)).amax(2)
    target-=target.mean(1,keepdim=True)
    target/=target.std(1,keepdim=True,unbiased=False).clamp_min(.02)
    return grids,target.clamp(-3.,3.).softmax(1)

def main():
    os.chdir(u.ROOT)
    assert os.environ["CUDA_VISIBLE_DEVICES"]==u.p.public.s.budget.GPU
    if torch.cuda.mem_get_info()[0]<1700*1024**2:
        raise RuntimeError("Wait for at least 1700 MiB free")
    torch.cuda.set_per_process_memory_fraction(.065)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    directory=u.OUT/"b_gsv_screen"
    directory.mkdir(exist_ok=True)
    if (directory/"selection.json").exists():
        print(u.legacy.read(directory/"selection.json"));return
    source=u.OUT/"gsv"
    bank=(tuple(np.load(source/f"l{k}.npy",mmap_mode="r") for k in (8,10,12)),
          np.load(source/"boq.npy",mmap_mode="r"),np.load(source/"gps.npy",mmap_mode="r"))
    rng=np.random.default_rng(7813)
    places=rng.choice(u.CONFIG["train_places"],512,replace=False)
    train,targets=examples(bank,places)
    held,truth=examples(bank,list(range(u.CONFIG["train_places"],u.CONFIG["train_places"]+u.CONFIG["monitor_places"])))
    torch.manual_seed(42)
    initial=u.RBRA(True).cuda().scorer
    results={}
    states={}
    for rate in (2e-5,2e-4,8e-4):
        scorer=deepcopy(initial)
        optimizer=torch.optim.AdamW(scorer.parameters(),lr=rate,weight_decay=.001)
        sampler=torch.Generator(device="cuda").manual_seed(3203)
        for _ in range(256):
            take=torch.randint(len(train),(64,),generator=sampler,device="cuda")
            output=scorer(train[take]).squeeze(-1)
            loss=F.kl_div(F.log_softmax(output,dim=1),targets[take],reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            scores=scorer(held).squeeze(-1)
            kl=float(F.kl_div(F.log_softmax(scores,dim=1),truth,reduction="batchmean"))
            results[str(rate)]=dict(held_kl=kl,top1=float((scores.argmax(1)==truth.argmax(1)).float().mean()),
                                    score_std=float(scores.std(1).mean()))
        states[str(rate)]={k:v.cpu() for k,v in scorer.state_dict().items()}
        del scorer,optimizer
    selected=min(results,key=lambda x:results[x]["held_kl"])
    torch.save(states,directory/"diagnostic_heads.pt")
    value=dict(rule="minimum GSV heldout regional KL, fixed 256 updates",
               train_places=places.tolist(),held_places=u.CONFIG["monitor_places"],
               rates=results,selected_lr=float(selected),main_training_lr=u.RATES[1],
               source=u.legacy.code_hash(Path(__file__)))
    u.legacy.write(directory/"selection.json",value)
    print(value,flush=True)

if __name__=="__main__":
    main()
