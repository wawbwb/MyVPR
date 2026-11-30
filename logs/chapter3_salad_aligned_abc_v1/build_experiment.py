"""Reuse locked aligned training loop, changing only named arm modules/loss."""
from pathlib import Path
import ast
out=Path(__file__).resolve().parent;root=out.parents[1]
source=(root/'logs/chapter3_salad_official_aligned_v1/experiment.py').read_text()
prefix=source[:source.index('def equivalence(')]
prefix=prefix.replace('from model import AlignedBase as SaladBase','from network import Experiment,load_baseline,BASE,ARMS,PHASE1,PHASE2,prototype_loss,cluster_stats')
prefix=prefix.replace("arm='base_aligned'","arm=CURRENT_ARM")
prefix=prefix.replace("BASE=ROOT/'logs/chapter3_salad_official_base'","BASE=ROOT/'logs/chapter3_salad_official_aligned_v1'")
prefix=prefix.replace('def gradcache(','def gradcache_ms(')
prefix=prefix.replace("else 'salad'","else name.split('.')[0] if name.startswith(('cbclf.','dynamic_dustbin.')) else '.'.join(name.split('.')[:2]) if name.startswith('ema.') else 'salad'")
# schedule_data in this prefix already reads BASE/schedule, which now means aligned baseline.
tree=ast.parse(source)
def extract(name):
    node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    first=min([node.lineno]+[d.lineno for d in node.decorator_list]);return '\n'.join(source.splitlines()[first-1:node.end_lineno])+'\n'
training=extract('train').replace("directory=OUT/'base_aligned'","directory=OUT/model.arm")
weights='''def state_weights(model):
    names={n for n,p in model.named_parameters() if p.requires_grad}
    return {n:v.detach().cpu() for n,v in model.state_dict().items() if n in names}

'''
additional=(out/'runner.py').read_text()
(out/'experiment.py').write_text(prefix+'\nCURRENT_ARM="setup"\n'+weights+extract('retrieve')+additional+'\n'+training+"\nif __name__=='__main__':main()\n")
# Only primary official Nordland benchmark; no legacy evaluator exists here.
(out/'benchmarks.py').write_text((root/'logs/chapter3_salad_official_aligned_v1/benchmarks.py').read_text())
(out/'launch.py').write_text('import experiment\nexperiment.main()\n')
for p in out.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
print('Five-arm locked-protocol sources built; no digests.',flush=True)
