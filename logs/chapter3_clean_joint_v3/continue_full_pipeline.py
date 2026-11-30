"""No-hash, metadata-audited, staged 2x2 -> S/H -> formal experiment."""
import os,sys
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import traceback,fcntl
import torch
from torch import nn
from scripts.train_clean_joint_v3 import OUT,SCHEDULE,metadata,configure,banks_open,train_group,create
from scripts.train_light_abc_vpr import read,write,GPU
from scripts.clean_joint_v3_eval import evaluate_a,evaluate
from public_eval_unconditional import public_evaluate
from scripts.clean_joint_v3_gates import select_a,select_bc,factorial
from scripts.clean_joint_v3_report import report

A_SPECS={"a_mlga_kl":("a",42,"mlga","kl_v2"),"a_crg_kl":("a",42,"crg","kl_v2"),
         "a_mlga_oneway":("a",42,"mlga","oneway"),"a_crg_oneway":("a",42,"crg","oneway")}


class OwnAB(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,layers,agg):
        return self.model(layers,agg,True)["z_ab"]


def same_tensors(left,right,exact=True):
    assert left.keys()==right.keys()
    maximum=max((v.cpu()-right[k].cpu()).abs().max().item() for k,v in left.items())
    assert maximum<= (0. if exact else 1e-6),maximum
    return maximum


def main():
    os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    assert read(OUT/"protocol_checks.json")["passed"]
    sources=["src/models/clean_joint_vpr_v3.py","scripts/train_clean_joint_v3.py",
             "scripts/clean_joint_v3_hybrid.py","scripts/clean_joint_v3_objective.py",
             "scripts/clean_joint_v3_eval.py","scripts/clean_joint_v3_gates.py",
             "scripts/clean_joint_v3_report.py","scripts/run_clean_joint_v3.py",
             "scripts/check_clean_joint_v3.py"]
    contract=dict(hash_policy="all hashing skipped by explicit user instruction",
        steps=1536,a_specs={k:list(v) for k,v in A_SPECS.items()},
        optimizer=dict(rates=[.00025,.0005,.0004],wd=.001,clip=1.,ema=.995,warmup=.05,final_lr=.2),
        encoding=dict(chunk_images=8,checkpoint_last_chunks=4,metric_batch=64),
        hybrid="first256 static; thereafter static first12, four hardest distinct anchors supply first legal unused rivals",
        losses=dict(kl="MS+.50KL+.08anchor AB/.20anchor ABC",oneway="MS+.15hard+.20keep+.03anchor AB/.05anchor ABC"),
        a_gate="R1_23>=BoQ;R1_20>=BoQ-2;boundary23>BoQ+.0015",
        b_gate="R1both>=A;boundary23>=A-.00005;safe_both<=.015",
        c_gate="R1both>=AB;R1_23>=BoQ;boundary23>AB+.0001 and ownAB+.0001;.0005<=cos23<=.025;safe_AB_and_own_both<=.015",
        score="boundary23+.5boundary20+.5worst154_23",sources=sources)
    if (OUT/"contract.json").exists():assert read(OUT/"contract.json")==contract
    else:write(OUT/"contract.json",contract)
    for name in sources:
        path=OUT/"source"/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert path.read_bytes()==(ROOT/name).read_bytes()
        else:path.write_bytes((ROOT/name).read_bytes())
    meta=OUT/"metadata_before.json"
    if meta.exists():assert metadata()==read(meta)
    else:write(meta,metadata())
    def status(name):
        write(OUT/"status.json",dict(phase=name,hash_checks=False));report(OUT)
    with (OUT/"pipeline.lock").open("a") as lock,Path("/tmp/chapter3_"+GPU+".lock").open("a") as gpu:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            official=configure()
            snapshot={k:v.cpu().clone() for k,v in official.state_dict().items()}
            banks,frozen=banks_open(read(ROOT/"logs/chapter3_joint_unified_v2/gsv/contract.json")["official_hash"])
            def integrity(label):
                same_tensors(snapshot,official.state_dict())
                assert metadata()==read(meta)
                write(OUT/(label+"_integrity.json"),dict(official_tensors_equal=True,historical_metadata_equal=True,hashing=False))
            status("smoke")
            specs=dict(A_SPECS)
            specs.update({"abc_"+a+"_"+loss:("abc",42,a,loss)
                          for a in ("mlga","crg") for loss in ("kl_v2","oneway")})
            smoke=train_group(official.aggregator,banks,frozen,specs,OUT/"smoke","static","",True)
            del smoke;integrity("smoke")
            status("pilot_a_training")
            models=train_group(official.aggregator,banks,frozen,A_SPECS,OUT/"pilot_a","static","")
            old=torch.load(ROOT/"logs/chapter3_clean_joint_v2/pilot/static/s_a_final.pt",map_location="cpu",weights_only=True)
            new=torch.load(OUT/"pilot_a/a_crg_kl_final.pt",map_location="cpu",weights_only=True)
            write(OUT/"pilot_a/v2_reproduction.json",{mode:same_tensors(old[mode],new[mode],False) for mode in ("online","ema")})
            status("pilot_a_gsv")
            results=evaluate_a(official.aggregator,banks,models,OUT/"pilot_a")
            write(OUT/"pilot_a/factorial.json",factorial(results))
            gate=select_a(results);write(OUT/"pilot_a/gate.json",gate)
            integrity("pilot_a")
            if not gate["passed"]:
                best=max(gate["candidates"],key=lambda n:gate["candidates"][n]["score"])
                gate.update(selected_arm=best,selected_a=best.split("_")[1],
                    selected_loss="kl_v2" if best.endswith("_kl") else "oneway",
                    continued_by_user_instruction=True)
                write(OUT/"pilot_a/gate.json",gate)
            a,loss=gate["selected_a"],gate["selected_loss"]
            reused=models[gate["selected_arm"]];del models
            status("pilot_bc_static")
            specs={n:(kind,42,a,loss) for n,kind in (("s_ab","ab"),("s_abc","abc"))}
            models=train_group(official.aggregator,banks,frozen,specs,OUT/"pilot_bc/static","static","")
            models["s_a"]=reused
            status("pilot_bc_hybrid")
            specs={"h_"+k:(k,42,a,loss) for k in ("a","ab","abc")}
            models.update(train_group(official.aggregator,banks,frozen,specs,OUT/"pilot_bc/hybrid","hybrid","h_ab"))
            status("pilot_bc_gsv")
            results=evaluate(official.aggregator,banks,models,OUT/"pilot_bc",("s","h"))
            gate_bc=select_bc(results);write(OUT/"pilot_bc/gate.json",gate_bc)
            integrity("pilot_bc")
            del models,reused
            if not gate_bc["passed"]:
                best=max(gate_bc["groups"],key=lambda p:gate_bc["groups"][p]["score"])
                gate_bc.update(selected_schedule={"s":"static","h":"hybrid"}[best],
                               continued_by_user_instruction=True)
                write(OUT/"pilot_bc/gate.json",gate_bc)
            regime=gate_bc["selected_schedule"]
            specs={"a42":("a",42,a,loss),"ab42":("ab",42,a,loss),
                   **{f"abc{s}":("abc",s,a,loss) for s in (42,43,44)}}
            status("formal_training")
            models=train_group(official.aggregator,banks,frozen,specs,OUT/"formal",regime,"ab42")
            reproduction={}
            for kind in ("a","ab","abc"):
                if regime=="static" and kind=="a":
                    original=OUT/"pilot_a"/(gate["selected_arm"]+"_final.pt")
                else:
                    prefix="s" if regime=="static" else "h"
                    original=OUT/"pilot_bc"/regime/(prefix+"_"+kind+"_final.pt")
                previous=torch.load(original,map_location="cpu",weights_only=True)
                current=torch.load(OUT/"formal"/(kind+"42_final.pt"),map_location="cpu",weights_only=True)
                reproduction[kind]={mode:same_tensors(previous[mode],current[mode]) for mode in ("online","ema")}
            write(OUT/"formal/pilot_reproduction.json",reproduction)
            for n,spec in specs.items():
                state=torch.load(OUT/"formal"/(n+"_final.pt"),map_location="cpu",weights_only=True)
                m,_=create(official.aggregator,*spec);m.load_state_dict(state["ema"]);m.eval()
                models[n+"_ema"]=m
            for n,m in list(models.items()):
                if n.startswith("abc"):models[n+"_own_ab"]=OwnAB(m)
            status("public_evaluation")
            public_evaluate(official,models,OUT/"formal")
            integrity("formal");status("complete")
        except Exception as e:
            write(OUT/"failure.json",dict(error=str(e),traceback=traceback.format_exc()))
            status("failed")
            raise


if __name__=="__main__":main()
