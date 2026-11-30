"""Run source-locked smoke, two shared-trajectory pilots, then gated formal."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import sys
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import fcntl,traceback
import torch
from torch import nn
from scripts.train_clean_joint_v2 import OUT,SCHEDULE,metadata,configure,banks_open,train_group,create,file_hash
from scripts.train_light_abc_vpr import read,write,sha,GPU,tensor_hash
from scripts.clean_joint_v2_eval import evaluate,select,report,public_evaluate

SOURCES=("src/models/clean_joint_vpr_v2.py","src/models/clean_joint_vpr.py",
    "src/models/conditional_complement.py","src/models/hcen_ablation.py","src/models/hcen_vpr.py",
    "scripts/train_clean_joint_v2.py","scripts/clean_joint_v2_mining.py","scripts/clean_joint_v2_batches.py",
    "scripts/clean_joint_v2_eval.py","scripts/run_clean_joint_v2.py","scripts/train_light_abc_vpr.py",
    "scripts/train_light_abc_v3.py","scripts/check_clean_joint_v2.py",
    "scripts/clean_joint_v2_history.py","scripts/check_clean_joint_v2_protocol.py",
    "scripts/train_clean_joint.py","scripts/clean_joint_mining.py","src/models/official_boq.py")


class OwnAB(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,layers,agg):
        return self.model(layers,agg,True)["z_ab"]


def main():
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    assert read(OUT/"protocol_checks.json")["passed"]
    contract=dict(sources={p:sha(ROOT/p) for p in SOURCES},steps=1536,schedule_sha256=sha(SCHEDULE),
        regimes=["static","balanced_online"],pilot_seed=42,driver="AB seed42",
        encoding=dict(chunk_images=8,activation_checkpoint=True,loss_images=64),
        base_queue="seed42 permutation, rotate3072 per block; shuffle covered3072 within block",
        extras="two new weighted anchors plus their two first unoccupied legal rivals",
        temperature=.25,refresh=256,loss="MS+.50KL+.08anchor AB; MS+.50KL+.20anchor ABC; half each",
        model="radial rho.025,slope.20;half tanh logits;shared DRA;STE.10",
        optimizer=dict(rates=[.00025,.0005,.0004],wd=.001,clip=1.,ema=.995,warmup=.05,final_fraction=.2),
        error_set="BoQ OR corresponding independent AB R@1 error, diagnostic only",
        formal="shared AB42 driver; online+EMA; no seed or EMA selection")
    path=OUT/"contract.json"
    if path.exists():assert read(path)==contract
    else:write(path,contract)
    for p in SOURCES:
        dest=OUT/"source"/p;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():assert sha(dest)==sha(ROOT/p)
        else:dest.write_bytes((ROOT/p).read_bytes())
    def status(name):
        write(OUT/"status.json",dict(phase=name,full_history_sha256="skipped; metadata only"))
        report(OUT)
    meta=OUT/"metadata_before.json"
    if meta.exists():assert metadata()==read(meta)
    else:write(meta,metadata())
    with (OUT/"pipeline.lock").open("a") as lock,Path("/tmp/chapter3_"+GPU+".lock").open("a") as gpu:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            official=configure();h=tensor_hash(official);banks,frozen=banks_open(h)
            status("smoke")
            specs={n:(k,42) for n,k in (("a","a"),("ab","ab"),("abc","abc"))}
            smoke=train_group(official.aggregator,banks,frozen,specs,OUT/"smoke","static","ab",True)
            del smoke
            write(OUT/"smoke/official_hash.json",dict(before=h,after=tensor_hash(official)))
            assert h==tensor_hash(official) and metadata()==read(meta)
            models={}
            for prefix,regime in (("s","static"),("m","balanced_online")):
                status("pilot_"+regime)
                specs={prefix+"_"+k:(k,42) for k in ("a","ab","abc")}
                models.update(train_group(official.aggregator,banks,frozen,specs,OUT/"pilot"/regime,regime,prefix+"_ab"))
            for kind in ("a","ab","abc"):
                left=read(OUT/"pilot/static/initial.json")["s_"+kind]
                right=read(OUT/"pilot/balanced_online/initial.json")["m_"+kind]
                assert left==right
            status("pilot_gsv")
            metrics=evaluate(official.aggregator,banks,models,OUT/"pilot",("s","m"))
            gate=select(metrics);gate.update(contract_sha256=sha(path),gsv_sha256=sha(OUT/"pilot/gsv.json"))
            write(OUT/"pilot/gate.json",gate)
            assert tensor_hash(official)==h and metadata()==read(meta)
            write(OUT/"pilot/integrity.json",dict(official_hash=h,metadata_unchanged=True))
            del models
            if not gate["passed"]:
                status("stopped_pilot_gate");return
            status("formal_"+gate["selected_regime"])
            specs={"a42":("a",42),"ab42":("ab",42),**{f"abc{s}":("abc",s) for s in (42,43,44)}}
            models=train_group(official.aggregator,banks,frozen,specs,OUT/"formal",gate["selected_regime"],"ab42")
            prefix="s" if gate["selected_regime"]=="static" else "m"
            reproduction={}
            for kind in ("a","ab","abc"):
                original=torch.load(OUT/"pilot"/gate["selected_regime"]/(prefix+"_"+kind+"_final.pt"),weights_only=True,map_location="cpu")
                final=torch.load(OUT/"formal"/(kind+"42_final.pt"),weights_only=True,map_location="cpu")
                for mode in ("online","ema"):
                    assert all(torch.equal(v,final[mode][k]) for k,v in original[mode].items())
                    reproduction[kind+"_"+mode]=0.
            write(OUT/"formal/pilot_reproduction.json",reproduction)
            for name,spec in specs.items():
                state=torch.load(OUT/"formal"/(name+"_final.pt"),weights_only=True,map_location="cpu")
                m,_=create(official.aggregator,*spec);m.load_state_dict(state["ema"]);m.eval()
                models[name+"_ema"]=m
            for name,m in list(models.items()):
                if name.startswith("abc"):models[name+"_own_ab"]=OwnAB(m)
            status("public_evaluation")
            public_evaluate(official,models,OUT/"formal")
            assert tensor_hash(official)==h and metadata()==read(meta)
            write(OUT/"formal/integrity.json",dict(official_hash=h,metadata_unchanged=True))
            status("complete")
        except Exception as e:
            write(OUT/"failure.json",dict(error=str(e),traceback=traceback.format_exc()))
            status("failed")
            raise


if __name__=="__main__":main()
