"""Download authorized public evaluation data only; never launch training.

AmsterTime: original PNG/JPEG bytes and metadata, verified repository MD5.
Nordland: published benchmark mirror, no video extraction or deletion.
Pitts: public split metadata only; images require the author's access link.
"""
import argparse
import concurrent.futures
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import zipfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
AMSTER_API = 'https://data.4tu.nl/v2/articles/d2ee2551-986a-46bc-8540-b43f5b01ec4d/versions/4'
AMSTER_FILE = 'https://data.4tu.nl/file/d2ee2551-986a-46bc-8540-b43f5b01ec4d/2482e7f7-90dd-4c1d-9563-637b8d23028d'
AMSTER_SIZE = 913361822
AMSTER_MD5 = 'b9229f138e5a3e0dfa2c21f8db8aa443'
NORDLAND = 'rsync://vandaldata.polito.it/sf_xl/VPR-datasets-downloader/nordland/'
PITTS_SPECS = 'https://www.di.ens.fr/willow/research/netvlad/data/netvlad_v100_datasets.tar.gz'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def digest(path, kind='sha256'):
    h = hashlib.new(kind)
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def curl(url, target, log, expected_md5=None, expected_size=None):
    if target.exists():
        if expected_md5 and digest(target,'md5')==expected_md5:
            return
        if not expected_md5 and target.stat().st_size>0:
            return
        raise ValueError('Existing file failed verification, retained: '+str(target))
    partial = target.with_suffix(target.suffix+'.part')
    command = ['curl','--http1.1','--location','--fail','--retry','3',
        '--connect-timeout','20','--speed-time','120','--speed-limit','1024',
        '--continue-at','-','--output',str(partial),url]
    with log.open('ab') as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)
    if expected_size is not None and partial.stat().st_size!=expected_size:
        raise ValueError('Unexpected downloaded size; partial retained')
    if expected_md5 and digest(partial,'md5')!=expected_md5:
        raise ValueError('Official repository MD5 mismatch; partial retained')
    partial.replace(target)


def safe_extract_zip(archive, output):
    output = output.resolve()
    output.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (output/info.filename).resolve()
            if not target.is_relative_to(output) or (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Unsafe archive member: '+info.filename)
        bad = z.testzip()
        if bad:
            raise ValueError('ZIP CRC failure: '+bad)
        for info in z.infolist():
            target = output/info.filename
            if info.is_dir():
                target.mkdir(parents=True,exist_ok=True)
                continue
            if target.exists():
                # Only accept byte-identical files on a resumed extraction.
                with z.open(info) as source:
                    expected = hashlib.sha256(source.read()).hexdigest()
                if digest(target)!=expected:
                    raise ValueError('Existing extracted file differs, retained: '+str(target))
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temp = target.with_suffix(target.suffix+'.extracting')
            with z.open(info) as source, temp.open('wb') as dest:
                shutil.copyfileobj(source,dest,1024*1024)
            temp.replace(target)


def owner(args, name):
    path = args.datasets/name
    identity = dict(dataset=name, job='extra_benchmarks_20261016_v1')
    if path.exists():
        marker = path/'download_owner.json'
        if not marker.is_file() or json.loads(marker.read_text())!=identity:
            raise ValueError('Refusing to mix with an existing unowned dataset: '+str(path))
    else:
        path.mkdir()
        write(path/'download_owner.json',identity)
    return path


def amstertime(args):
    path = owner(args,'amstertime')
    raw = path/'raw_data'
    raw.mkdir(exist_ok=True)
    archive = raw/'AmsterTime-v1.0.zip'
    curl(AMSTER_FILE,archive,args.work/'amstertime_download.log',AMSTER_MD5,AMSTER_SIZE)
    write(path/'progress.json',dict(phase='extracting',time=now()))
    extract = raw/'extracted'
    safe_extract_zip(archive,extract)
    roots = []
    for old in extract.rglob('old'):
        if old.is_dir() and (old.parent/'new').is_dir():
            roots.append(old.parent)
    if len(roots)!=1:
        raise ValueError('Expected one official old/new image pair root')
    data = roots[0]
    old = {p.stem:p for p in (data/'old').glob('*.jpg')}
    new = {p.stem:p for p in (data/'new').glob('*.png')}
    if len(old)!=1231 or set(old)!=set(new):
        raise ValueError('Expected1231 matching original old/new pairs')
    files = {p.relative_to(path).as_posix():digest(p) for p in sorted(data.rglob('*')) if p.is_file()}
    write(path/'files_sha256.json',files)
    for name in ('old','new'):
        link = path/name
        destination = data/name
        if link.is_symlink():
            if link.resolve()!=destination.resolve():
                raise ValueError('Conflicting dataset link')
        elif link.exists():
            raise ValueError('Refusing to overwrite existing native image directory')
        else:
            link.symlink_to(os.path.relpath(destination,path),target_is_directory=True)
    result = dict(complete=True,dataset='amstertime',time=now(),source=AMSTER_FILE,
        metadata_source=AMSTER_API,license='CC0 per4TU repository metadata',
        official_archive_md5=AMSTER_MD5,archive_sha256=digest(archive),
        original_pairs=1231,queries=1231,references=1231,
        image_root=str(data),native_shortcuts=['old','new'],
        image_bytes_preserved=True,scope='Downloaded data only; no training or retrieval evaluation')
    write(path/'download_completed.json',result)
    write(path/'progress.json',dict(phase='complete',time=now()))
    return result


def nordland(args):
    path = owner(args,'nordland')
    write(path/'progress.json',dict(phase='downloading',source=NORDLAND,time=now()))
    with (args.work/'nordland_download.log').open('ab') as log:
        subprocess.run(['rsync','-rlt','--safe-links','--partial','--append-verify',
            '--contimeout=20','--timeout=90','--info=progress2','--stats',
            NORDLAND,str(path)+'/'],stdout=log,stderr=subprocess.STDOUT,check=True)
    database = sorted((path/'images/test/database').glob('*.jpg'))
    queries = sorted((path/'images/test/queries').glob('*.jpg'))
    if len(database)!=27592 or len(queries)!=27592:
        raise ValueError(f'Unexpected standard Nordland counts: db={len(database)},q={len(queries)}')
    write(path/'progress.json',dict(phase='verifying',time=now()))
    inventory = {p.relative_to(path).as_posix():digest(p) for p in sorted(path.rglob('*'))
                 if p.is_file() and p.name not in ('progress.json','download_owner.json',
                    'download_completed.json','files_sha256.json')}
    write(path/'files_sha256.json',inventory)
    result = dict(complete=True,dataset='nordland',time=now(),source=NORDLAND,
        source_documentation='https://github.com/gmberton/VPR-datasets-downloader#nordland',
        queries=len(queries),references=len(database),locally_hashed_files=len(inventory),
        checksum_status='Local SHA256 inventory; not claimed to be author-published hashes',
        scope='Data only. Standard mirror uses Patch-NetVLAD splits; evaluation direction, sampling and frame tolerance must be matched separately to BoQ')
    write(path/'download_completed.json',result)
    write(path/'progress.json',dict(phase='complete',time=now()))
    return result


def pitts_metadata(args):
    path = owner(args,'pitts30k-test')
    raw = path/'raw_data'
    raw.mkdir(exist_ok=True)
    archive = raw/'netvlad_v100_datasets.tar.gz'
    curl(PITTS_SPECS,archive,args.work/'pitts_metadata_download.log')
    with tarfile.open(archive,'r:gz') as tar:
        candidates = [m for m in tar.getmembers() if m.isfile() and Path(m.name).name=='pitts30k_test.mat']
        if len(candidates)!=1:
            raise ValueError('Expected original pitts30k_test.mat metadata')
        target = path/'pitts30k_test.mat'
        with tar.extractfile(candidates[0]) as source:
            content = source.read()
        if target.exists() and target.read_bytes()!=content:
            raise ValueError('Existing Pitts split metadata differs')
        if not target.exists():
            with target.open('xb') as stream:
                stream.write(content)
    result = dict(complete=False,dataset='pitts30k-test',time=now(),
        phase='awaiting_authorized_image_download_link',metadata_source=PITTS_SPECS,
        metadata_sha256=digest(target),
        access_instructions='https://www.di.ens.fr/willow/research/netvlad/',
        reason='Original image access is on request; user has no author-provided link. No image mirror substituted or access request sent.')
    write(path/'download_status.json',result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',type=Path,default=ROOT/'datasets')
    p.add_argument('--work',type=Path,default=ROOT/'.cache/extra_benchmarks_20261016_v1')
    args = p.parse_args()
    args.datasets = args.datasets.resolve()
    args.work = args.work.resolve()
    if args.datasets!=ROOT/'datasets' or args.work.parent!=ROOT/'.cache' or not args.work.name.startswith('extra_benchmarks_'):
        p.error('Use existing project datasets and isolated .cache/extra_benchmarks_<version>')
    if shutil.disk_usage(args.datasets).free < 8*1024**3:
        raise ValueError('Need at least8GiB free for download/extraction')
    args.work.mkdir(exist_ok=True)
    import fcntl
    with (args.work/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result = dict(started_at=now(),scope='Downloads only; no GPU or training',datasets={})
        def task(name,fn):
            try:
                return name,fn(args)
            except Exception as error:
                return name,dict(complete=False,phase='failed',time=now(),error_type=type(error).__name__,error=str(error))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(task,name,fn) for name,fn in
                     (('amstertime',amstertime),('nordland',nordland),('pitts30k-test',pitts_metadata))]
            for future in concurrent.futures.as_completed(futures):
                name,value=future.result()
                result['datasets'][name]=value
                write(args.work/'status.json',result)
                print(name,json.dumps(value),flush=True)
        result['finished_at']=now()
        write(args.work/'status.json',result)


if __name__=='__main__':
    main()
