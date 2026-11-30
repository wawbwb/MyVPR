"""Isolated aligned hyperparameter baseline, deriving sealed data/RNG helpers."""
from pathlib import Path
import ast
out=Path(__file__).resolve().parent;root=out.parents[1]
source=(root/'logs/chapter3_salad_official_base/experiment.py').read_text()
prefix=source[:source.index('def schedule_data(')]
prefix=prefix.replace('from model import SaladBase','from model import AlignedBase as SaladBase')
prefix=prefix.replace("arm='salad_base'","arm='base_aligned'")
a=prefix.index('def objective(');b=prefix.index('class EpochBatches(',a)
prefix=prefix[:a]+'''def objective(z,labels,coordinates=None):
    pairs=MINER(z,labels)
    return MS(z,labels,pairs),dict(positive_pairs=len(pairs[0]),negative_pairs=len(pairs[2]))

'''+prefix[b:]
cache=source[source.index('def gradcache('):source.index('def equivalence(')]
(out/'experiment.py').write_text(prefix+cache+(out/'runner.py').read_text()+"\nif __name__=='__main__':main()\n")
(out/'launch.py').write_text('import experiment\nexperiment.main()\n')
for p in out.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
print('Built independent aligned baseline; no hashes',flush=True)
