"""Keep only the official Pitts30k-test split from a user-supplied mirror ZIP.

No image resampling/recompression, training, or downloads. Official MAT order,
image identities and UTM coordinates are checked before extraction. Only the
explicit source archive can optionally be removed, after full verification.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.spatial import cKDTree


OFFICIAL_MAT_SHA256 = 'c5b97c0d29b87cf2e8f52efaa2de954e03e552c04c04b8ced567e4e085ab37bd'
IMAGE_ID = re.compile(r'@(\d{6})@\d+@.*@(pitch\d+_yaw\d+)@\.jpg$')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_bytes(path, data):
    """Resume identical files, but never overwrite a different existing file."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing file differs; retained: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.prepare-part')
    if temporary.exists():
        raise FileExistsError(f'Inspect interrupted temporary file: {temporary}')
    with temporary.open('xb') as stream:
        stream.write(data)
    temporary.replace(path)


def save_json(path, value):
    save_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode())


def save_numpy(path, value, allow_pickle=False):
    stream = io.BytesIO()
    np.save(stream, value, allow_pickle=allow_pickle)
    save_bytes(path, stream.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--remove-archive', action='store_true')
    args = parser.parse_args()
    archive = args.archive.resolve(strict=True)
    output = args.output.resolve(strict=True)
    if not archive.is_file() or archive.suffix.lower() != '.zip':
        parser.error('Expected an existing ZIP file')
    if output.name != 'pitts30k-test':
        parser.error('Output must be the existing pitts30k-test metadata directory')
    if (output / 'download_completed.json').exists():
        parser.error('Already completed; inspect download_completed.json')
    mat = output / 'pitts30k_test.mat'
    if sha(mat) != OFFICIAL_MAT_SHA256:
        raise ValueError('Unexpected official MAT SHA256')
    official = loadmat(mat, squeeze_me=True, struct_as_record=False)['dbStruct']
    if (int(official.numImages), int(official.numQueries)) != (10000, 6816):
        raise ValueError('Unexpected official test split size')
    if float(official.posDistThr) != 25.0 or float(official.posDistSqThr) != 625.0:
        raise ValueError('Unexpected positive-distance protocol')
    archive_hash = sha(archive)
    archive_size = archive.stat().st_size
    records = []
    paths = {}
    dimensions = Counter()
    max_coordinate_error = 0.0
    with zipfile.ZipFile(archive) as source:
        infos = source.infolist()
        if len({i.filename for i in infos}) != len(infos):
            raise ValueError('Duplicate ZIP member names')
        print('Checking ZIP CRC for every member...', flush=True)
        bad = source.testzip()
        if bad is not None:
            raise ValueError(f'ZIP CRC failure: {bad}')
        selected = []
        duplicate_members = []
        for role, names, coordinates in (
            ('database', official.dbImageFns, official.utmDb),
            ('queries', official.qImageFns, official.utmQ),
        ):
            index = {}
            for info in infos:
                if info.is_dir() or not info.filename.startswith(f'pitts30k/images/test/{role}/'):
                    continue
                basename = Path(info.filename).name
                match = IMAGE_ID.search(basename)
                if match is None:
                    if re.search(r'@\(\d+\)\.jpg$', basename):
                        duplicate_members.append(info)
                        continue
                    raise ValueError(f'Unexpected test member: {info.filename}')
                key = f'{match[1]}_{match[2]}.jpg'
                if key in index:
                    raise ValueError(f'Duplicate image identity: {key}')
                index[key] = info
            expected_keys = [Path(str(name)).name for name in names]
            if len(set(expected_keys)) != len(expected_keys) or set(index) != set(expected_keys):
                raise ValueError(f'Official identity set differs: {role}')
            role_paths = []
            for j, (name, key) in enumerate(zip(names, expected_keys)):
                info = index[key]
                fields = Path(info.filename).name.split('@')
                delta = max(abs(float(fields[1]) - float(coordinates[0, j])),
                            abs(float(fields[2]) - float(coordinates[1, j])))
                if delta > 0.011:
                    raise ValueError(f'UTM coordinate mismatch: {info.filename}')
                max_coordinate_error = max(max_coordinate_error, delta)
                relative = Path('database' if role == 'database' else 'queries_real') / str(name)
                target = (output / relative).resolve()
                if not target.is_relative_to(output) or not str(name).endswith(key):
                    raise ValueError('Unsafe official image path')
                role_paths.append(relative.as_posix())
                selected.append((role, j, info, target, relative.as_posix()))
            paths[role] = np.asarray(role_paths)
        print(f'Official identities/coordinates matched: {len(selected)} images', flush=True)
        duplicate_identical = 0
        duplicate_different = 0
        for info in duplicate_members:
            original_name = re.sub(r'\(\d+\)(?=\.jpg$)', '', info.filename)
            original = source.getinfo(original_name)
            if source.read(original) == source.read(info):
                duplicate_identical += 1
            else:
                duplicate_different += 1
        for count, (role, j, info, target, relative) in enumerate(selected, 1):
            data = source.read(info)
            with Image.open(io.BytesIO(data)) as image:
                image.load()  # fully decode every retained image, not only its header
                if image.format != 'JPEG' or image.mode != 'RGB' or image.size != (640, 480):
                    raise ValueError(f'Unexpected image properties: {info.filename}')
                dimensions[f'{image.width}x{image.height}'] += 1
            save_bytes(target, data)
            image_sha = hashlib.sha256(data).hexdigest()
            if sha(target) != image_sha:
                raise ValueError(f'Extracted file checksum mismatch: {target}')
            records.append(dict(role=role, official_index=j, official_name=str(
                official.dbImageFns[j] if role == 'database' else official.qImageFns[j]),
                archive_member=info.filename, path=relative, bytes=len(data), sha256=image_sha))
            if count % 1000 == 0 or count == len(selected):
                print(f'Extracted, decoded and SHA256 verified {count}/{len(selected)}', flush=True)
        selected_names = {item[2].filename for item in selected}
        excluded = Counter()
        for info in infos:
            if info.is_dir() or info.filename in selected_names:
                continue
            if info.filename.startswith('__MACOSX/'):
                excluded['macos_metadata'] += 1
            elif '/images/train/' in info.filename:
                excluded['unused_train_images'] += 1
            elif '/images/val/' in info.filename:
                excluded['already_available_val_images'] += 1
            elif re.search(r'@\(\d+\)\.jpg$', info.filename):
                excluded['test_suffix_copies'] += 1
            else:
                excluded['maps_or_other'] += 1
    db_xy = np.asarray(official.utmDb, dtype=np.float64).T
    q_xy = np.asarray(official.utmQ, dtype=np.float64).T
    tree = cKDTree(db_xy)
    gt = np.empty(len(q_xy), dtype=object)
    for j, point in enumerate(q_xy):
        candidates = np.asarray(tree.query_ball_point(point, r=25.000001), dtype=np.int64)
        squared = ((db_xy[candidates] - point) ** 2).sum(axis=1)
        gt[j] = np.sort(candidates[squared <= 625.0])
        if not len(gt[j]):
            raise ValueError(f'Query without 25m positives: {j}')
    metadata = {
        'pitts30k_test_dbImages.npy': paths['database'],
        'pitts30k_test_qImages.npy': paths['queries'],
        'pitts30k_test_gt_25m.npy': gt,
    }
    for name, value in metadata.items():
        save_numpy(output / name, value, allow_pickle=name.endswith('gt_25m.npy'))
    image_files = list((output / 'database').rglob('*.jpg')) + list((output / 'queries_real').rglob('*.jpg'))
    if len(image_files) != 16816:
        raise ValueError('Unexpected extracted image count')
    save_json(output / 'files_sha256.json', records)
    report = dict(
        complete=True, dataset='pitts30k-test', completed_utc=datetime.now(timezone.utc).isoformat(),
        source='User-uploaded Heywhale mirror: https://www.heywhale.com/mw/dataset/68246d7fe0112fbd79e0843f/file',
        archive_path=str(archive), archive_sha256=archive_hash, archive_bytes=archive_size,
        official_mat_sha256=OFFICIAL_MAT_SHA256, references=10000, queries=6816,
        images_bytes=sum(r['bytes'] for r in records), image_dimensions=dict(dimensions),
        all_zip_crc_pass=True, all_selected_images_decoded=True, all_extracted_sha256_pass=True,
        official_identity_order_preserved=True, max_utm_rounding_error_m=max_coordinate_error,
        ground_truth='Official MAT UTM Euclidean squared distance <= 625 (25 metres), zero-based database indices',
        positive_count_min=min(map(len, gt)), positive_count_max=max(map(len, gt)),
        excluded_members=dict(excluded), suffix_copies_identical=duplicate_identical,
        suffix_copies_different=duplicate_different,
        metadata_sha256={name: sha(output / name) for name in metadata},
        files_manifest_sha256=sha(output / 'files_sha256.json'),
        archive_removal_requested=args.remove_archive,
        limitation='Official split identities/coordinates verified; mirror JPEG bytes have no author-provided reference hash. No benchmark evaluation has run.',
    )
    save_json(output / 'download_completed.json', report)
    if args.remove_archive:
        # Exact user-named file only, after all retained data and metadata pass.
        if archive.is_symlink() or archive.stat().st_size != archive_size or sha(archive) != archive_hash:
            raise ValueError('Archive changed; refusing removal')
        archive.unlink()
        save_json(output / 'archive_removed.json', dict(path=str(archive), sha256=archive_hash,
                  reason='User requested only needed data; verified test images and metadata retained'))
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print('DONE; source archive removed' if args.remove_archive else 'DONE; source archive retained', flush=True)


if __name__ == '__main__':
    main()
