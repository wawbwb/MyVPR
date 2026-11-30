"""Check/migrate an archived Chapter3 experiment without editing sealed code.

Default: read-only prerequisite check. --run requires a fresh output directory.
Never downloads weights or data. GPU override is applied to the new process only.
"""
from pathlib import Path
import argparse,json,os,re,shutil,subprocess,sys,types

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',default='logs/chapter3_salad_aligned_abc_v1')
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--output',help='Fresh logs/<name> directory, mandatory for --run')
    parser.add_argument('--run',action='store_true',help='Explicitly start the requested experiment after checks')
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    source=(root/args.experiment).resolve()
    if source.parent!=root/'logs' or not (source/'experiment.py').is_file():parser.error('experiment must be an existing immediate logs/<name> directory')
    required=[root/'datasets/gsv_cities/Dataframes',root/'datasets/gsv_cities/Images',root/'datasets/pitts30k-test',root/'datasets/msls-val',root/'datasets/nordland/images/test',
        Path.home()/'.cache/torch/hub/facebookresearch_dinov2_main',Path.home()/'.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth']
    meta=root/'logs/chapter3_salad_official_spclf_f128_v1/official_nordland'
    required += [meta/n for n in ('Nordland_dbImages.npy','Nordland_qImages.npy','Nordland_gt.npy')]
    if source.name=='chapter3_salad_aligned_abc_v1':required.append(root/'logs/chapter3_salad_official_aligned_v1/base_aligned/final.pt')
    missing=[str(p) for p in required if not p.exists()]
    print(json.dumps({'mode':'run' if args.run else 'check_only','source':str(source),'gpu':args.gpu,'missing_inputs':missing,'weights_and_datasets_are_intentionally_not_in_Git':True},indent=2))
    if not args.run:return 1 if missing else 0
    if missing:parser.error('Provide the listed local inputs first; this tool does not download or synthesize them')
    if not args.output:parser.error('--run requires --output logs/<fresh_name>; archived results are not a runnable checkpoint')
    output=(root/args.output).resolve()
    if output.parent!=root/'logs' or output.exists() or output==source:parser.error('output must be a new immediate logs/<name> directory')
    gpu_uuid=subprocess.check_output(['nvidia-smi','--id='+args.gpu,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',gpu_uuid):parser.error('Cannot resolve selected GPU UUID')
    # Copy source only: do not copy complete/pid/status/checkpoint files that
    # would make an archived run look already completed on the new server.
    output.mkdir()
    for p in source.rglob('*.py'):
        if '__pycache__' in p.parts:continue
        target=output/p.relative_to(source);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    for name in ('request.txt','a_spec_resolution.json'):
        if (source/name).exists():shutil.copy2(source/name,output/name)
    os.environ['CUDA_VISIBLE_DEVICES']=gpu_uuid;os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
    code=(output/'experiment.py').read_text()
    code=re.sub(r'GPU-[0-9a-fA-F-]{36}',gpu_uuid,code)
    module=types.ModuleType('experiment');module.__file__=str(output/'experiment.py');sys.modules['experiment']=module
    sys.path.insert(0,str(root));sys.path.insert(0,str(output));os.chdir(root)
    (output/'portable_launch.json').write_text(json.dumps({'source':str(source),'gpu_uuid':gpu_uuid,'output':str(output),'source_only_copy':True,'archived_files_modified':False},indent=2))
    exec(compile(code,module.__file__,'exec'),module.__dict__)
    module.main();return 0

if __name__=='__main__':raise SystemExit(main())
