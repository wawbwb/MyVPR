"""Derive unchanged training/data/GradCache helpers from the sealed baseline."""
from pathlib import Path
import ast
out=Path(__file__).resolve().parent;root=out.parents[1]
source=(root/'logs/chapter3_salad_official_base/experiment.py').read_text()
prefix=source[:source.index('def schedule_data(')]
prefix=prefix.replace('from model import SaladBase','from network import SaladExperiment,load_history,BASE,HISTORY,cluster_gram,offdiag\nfrom benchmarks import build,nordland')
prefix=prefix.replace("arm='salad_base'","arm=CURRENT_ARM")
prefix+="\nARMS=('arm_a_spclf','arm_b_f128')\nCURRENT_ARM='setup'\nSETS=('pitts-test','msls-val','nordland-salad','nordland-legacy')\n\n"
cache=source[source.index('def gradcache('):source.index('def smoke(')]
cache=cache.replace("else 'salad'","else 'spclf' if name.startswith('spclf.') else '.'.join(name.split('.')[:2]) if name.startswith('f128.') else 'salad'")
cache=cache.replace("images.split(4)","images.split(5)").replace("gps,precision,4,check_replay=True)","gps,precision,5,check_replay=True)")
cache=cache.replace("write(OUT/'gradcache_equivalence.json',result)","write(OUT/(model.arm+'_gradcache_equivalence.json'),result)")
training=source[source.index('def train('):source.index('@torch.no_grad()\ndef evaluate(')]
training=training.replace("directory=OUT/'salad_base'","directory=OUT/model.arm")
training=training.replace("n.startswith('salad.') or n.startswith('dino.norm.')","n.startswith(('spclf.','f128.','salad.','dino.norm.'))")
training=training.replace("                torch.save({n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('spclf.','f128.','salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},directory/f'epoch_{int(epoch)}.pt')\n",'')
additional=(out/'runner.py').read_text()
(out/'experiment.py').write_text(prefix+cache+additional+'\n'+training+"\nif __name__=='__main__':main()\n")
(out/'launch.py').write_text('import experiment\nexperiment.main()\n')
for path in out.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
print('Built isolated experiment; syntax passed; no hashes.',flush=True)
