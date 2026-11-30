"""Derive isolated BC experiment from read-only matched predecessor; no digests."""
from pathlib import Path
import ast
out=Path(__file__).resolve().parent
root=out.parents[1]
old=root/'logs/chapter3_salad_official_ablation_v1'
network=(old/'network.py').read_text()
network=network.replace("'arm_abc')", "'arm_abc','arm_b','arm_bc_margin')")
network=network.replace("self.a=a if arm!='salad_base' else None", "self.a=a if arm in ('arm_a','arm_ab','arm_abc') else None")
network=network.replace("arm in ('arm_ab','arm_abc')", "arm in ('arm_ab','arm_abc','arm_b','arm_bc_margin')")
network=network.replace("offdiag(clusters@clusters.transpose(1,2)).square().mean(1)","F.relu(offdiag(clusters@clusters.transpose(1,2)).abs()-.15).square().mean(1)")
# Expose same-weight A on/off without repeating the trainable backbone tail.
marker="        spatial=self.a((l8,l10,last)) if self.a is not None else last"
network=network.replace(marker,"        return self.readout((l8,l10,last,cls),return_aux=return_aux)\n\n    def features(self,tokens,grid):\n        l8=tokens[:,1:].transpose(1,2).reshape(len(tokens),768,*grid)\n        x=tokens;l10=None\n        for i,block in enumerate(self.dino.blocks[8:],8):\n            x=block(x)\n            if i==9:l10=x[:,1:].transpose(1,2).reshape(len(x),768,*grid)\n        x=self.dino.norm(x)\n        return l8,l10,x[:,1:].transpose(1,2).reshape(len(x),768,*grid).contiguous(),x[:,0]\n\n    def readout(self,features,disable_a=False,return_aux=False):\n        l8,l10,last,cls=features\n        spatial=self.a((l8,l10,last)) if self.a is not None and not disable_a else last")
(out/'network.py').write_text(network)
bench=(old/'benchmarks.py').read_text()
start=bench.index('def amstertime():');end=bench.index('def build(name):')
bench=bench[:start]+bench[end:]
bench=bench.replace("return {'nordland':nordland,'amstertime':amstertime}[name]()","assert name=='nordland',name\n    return nordland()")
bench=bench.replace("('nordland','amstertime')","('nordland',)")
(out/'benchmarks.py').write_text(bench)
runner=(old/'runner_functions.py').read_text()
runner=runner.replace("model.arm=='arm_abc'", "model.arm=='arm_bc_margin'")
runner=runner.replace("sum(p.numel() for p in model.a.parameters())","0 if model.a is None else sum(p.numel() for p in model.a.parameters())")
runner=runner.replace("assert counts['arm_ab']==counts['arm_abc'] and states['arm_a']['A']==1229698", "assert counts['arm_b']==counts['arm_bc_margin'] and states['arm_b']['B']==1181376\n    assert all(value==0. for value in errors.values()),errors")
runner=runner.replace("AB_ABC_same_structure_and_initial_tensors=True", "B_BC_same_structure_and_initial_tensors=True")
# Unequal microchunks also check per-sample regularizer weighting for the last batch.
runner=runner.replace("images.split(4)","images.split(5)").replace("gps,precision,4,check_replay=True)","gps,precision,5,check_replay=True)")
runner=runner.replace("query_only=reuse and name in ('pitts-test','msls-val')","query_only=reuse")
runner=runner.replace("cos=[];squares=[];ratios=", "cos=[];squares=[];exceed=[];ratios=")
runner=runner.replace("squares.extend(off.square().mean(1).cpu().tolist())", "squares.extend(off.square().mean(1).cpu().tolist());exceed.extend((off.abs()>.15).float().mean(1).cpu().tolist())")
runner=runner.replace("BASE/'salad_base'/(name+'_322.'+ext)", "PRIOR/arm/(name+'_322.'+ext)")
runner=runner.replace("offdiagonal_squared_mean=float(np.mean(squares)),", "offdiagonal_squared_mean=float(np.mean(squares)),absolute_cosine_over_015_fraction=float(np.mean(exceed)),")
runner=runner.replace("squared=np.asarray(squares,np.float32),", "squared=np.asarray(squares,np.float32),over015=np.asarray(exceed,np.float32),")
# Main is replaced below; no call to historical AmsterTime evaluation paths.
runner=runner[:runner.index('def supplement_baseline(')]
# Remove unreachable AmsterTime retrieval branch to make allowed scope explicit.
start=runner.index("        if name=='amstertime':\n            top_reverse")
end=runner.index("        result['protocol']",start)
runner=runner[:start]+"        result=metrics(hits);np.savez_compressed(target.with_suffix('.npz'),query_ids=q,top20=top,hits=hits)\n"+runner[end:]
runner=runner.replace("mask=np.ones(len(z),bool) if name=='amstertime' else indexes>=nr", "mask=indexes>=nr")
runner=runner.replace("(len(dataset) if name=='amstertime' else dataset.num_queries)","dataset.num_queries")
runner=runner.replace("'Both directions/all2462 images' if name=='amstertime' else 'Query images only'", "'Query images only'")
runner+=(out/'orchestration.py').read_text()
(out/'runner_functions.py').write_text(runner)
builder=(old/'build_experiment.py').read_text()
builder=builder.replace("ARMS=(\\'arm_a\\',\\'arm_ab\\',\\'arm_abc\\')", "ARMS=(\\'arm_b\\',\\'arm_bc_margin\\')")
(out/'build_experiment.py').write_text(builder)
exec(compile(builder,str(out/'build_experiment.py'),'exec'),{'__file__':str(out/'build_experiment.py')})
for path in out.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
print('BUILT isolated BC sources, AST passed; no hashes',flush=True)
