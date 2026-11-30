"""Derive the runner from sealed baseline helpers without modifying that directory."""
from pathlib import Path
out=Path(__file__).resolve().parent;root=out.parents[1]
source=(root/'logs/chapter3_salad_official_base/experiment.py').read_text()
prefix=source[:source.index('def schedule_data(')]
prefix=prefix.replace('from model import SaladBase','from network import SaladAblation,load_trained_baseline,BASE,cluster_gram,offdiag\nfrom benchmarks import build,validate_extra')
prefix=prefix.replace("arm='salad_base'","arm=CURRENT_ARM")
prefix+='\nARMS=(\'arm_a\',\'arm_ab\',\'arm_abc\')\nCURRENT_ARM=\'setup\'\n\n'
health=source[source.index('def gradient_health('):source.index('def equivalence(')]
health=health.replace("else 'salad'","else name.split('.')[0] if name.startswith('a.') else '.'.join(name.split('.')[:2]) if name.startswith('b.') else 'salad'")
training=source[source.index('def train('):source.index('@torch.no_grad()\ndef evaluate(')]
training=training.replace("directory=OUT/'salad_base'","directory=OUT/model.arm")
training=training.replace("n.startswith('salad.') or n.startswith('dino.norm.')","n.startswith(('a.','b.','salad.','dino.norm.'))")
training=training.replace("                torch.save({n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('a.','b.','salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},directory/f'epoch_{int(epoch)}.pt')\n",'')
additional=(out/'runner_functions.py').read_text()
(out/'experiment.py').write_text(prefix+health+additional+'\n'+training+'\nif __name__==\'__main__\':main()\n')
(out/'launch.py').write_text('import experiment\nexperiment.main()\n')
