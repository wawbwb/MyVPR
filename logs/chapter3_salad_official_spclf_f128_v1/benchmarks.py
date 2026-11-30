"""Explicit Winter-gallery/Summer-query Nordland fallback and legacy split."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
ROOT=Path(__file__).resolve().parents[2]
def transform():return T.Compose([T.Resize((322,322),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
class LocalImages(Dataset):
    def __init__(self,paths,nref,truth,protocol):
        self.paths=paths;self.num_references=nref;self.num_queries=len(truth);self.ground_truth=truth;self.protocol=protocol;self.transform=transform()
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        with Image.open(self.paths[index]) as im:image=self.transform(im.convert('RGB'))
        return image,index
def nordland(out=None):
    from scipy.spatial import cKDTree
    root=ROOT/'datasets/nordland';d=root/'images/test'
    summer=(d/'database_images_paths.txt').read_text().splitlines();winter=(d/'queries_images_paths.txt').read_text().splitlines()
    assert len(summer)==len(winter)==27592
    for role,names in [('database',summer),('queries',winter)]:
        assert {p.name for p in (d/role).glob('*.jpg')}==set(names)
        assert [int(n.split('@')[7]) for n in names]==list(range(27592)), 'Use actual aligned filename frame IDs, not lexical sort'
    official=Path(__file__).resolve().parent/'official_nordland'
    # Official metadata is mandatory; no generated-GT fallback in this run anymore.
    official_db=np.load(official/'Nordland_dbImages.npy')
    official_q=np.load(official/'Nordland_qImages.npy')
    official_gt=np.load(official/'Nordland_gt.npy',allow_pickle=True)
    db_indices=np.asarray([int(Path(str(x)).stem) for x in official_db],np.int64)
    query_ordinals=np.asarray([int(Path(str(x)).stem) for x in official_q],np.int64)
    assert len(official_gt)==len(official_q)==2760 and len(official_db)==27592
    np.testing.assert_array_equal(db_indices,np.arange(27592))
    np.testing.assert_array_equal(query_ordinals,np.arange(2760))
    frames=query_ordinals*10
    truth=[np.asarray(x,np.int64) for x in official_gt]
    assert all(np.array_equal(pos,np.arange(max(0,int(i)-1),min(27592,int(i)+2))) for pos,i in zip(truth,frames))
    coords=lambda names:np.asarray([[float(n.split('@')[1]),float(n.split('@')[2])] for n in names],np.float64)
    legacy=cKDTree(coords(summer)).query_ball_point(coords(winter),25.)
    paths=[d/'queries'/n for n in winter]+[d/'database'/n for n in summer]
    for p in paths:assert p.is_file() and p.stat().st_size>0,p
    protocol=dict(name='Nordland-SALAD requested local fallback, Winter DB / Summer queries',
        references=27592,queries=2760,query_frame_ids=frames.tolist(),sampling='Aligned integer filename pano/frame IDs 0,10,20,...,27590',
        positive_rule='abs(database_frame_id-query_frame_id)<2, exactly +/-1 frame, no pseudo-UTM in main GT',
        database_local_directory=str(d/'queries'),database_season='Winter',query_local_directory=str(d/'database'),query_season='Summer',
        direction_evidence='Visual checks at aligned frame IDs 0,6000,15000,25000: local database shows green summer scenery; local queries shows snow-covered winter scenery. Direction swapped for primary only.',
        official_precomputed_index_available=True,official_index_note='Official metadata downloaded after initial local search; all2760 positive sets match exactly. Frame mapping verified against official metadata. No pixel-equivalence claim for the separately packaged mirror.',
        official_loader='https://github.com/serizba/salad/blob/main/dataloaders/val/NordlandDataset.py',
        legacy_direction='Summer gallery/local database, Winter queries/local queries',legacy_queries=27592,legacy_positive_rule='Existing author-filename pseudo-UTM Euclidean radius25m (approximately +/-10 frames), unchanged',
        official_metadata_downloaded_at_user_request=True,image_or_weight_downloads=False,no_hashes=True)
    ds=LocalImages(paths,27592,[np.asarray(x,np.int64) for x in legacy],protocol)
    ds.primary_frames=frames;ds.primary_truth=truth;ds.official_db_images=official_db;ds.official_query_images=official_q
    if out is not None:
        (out/'nordland_protocol.json').write_text(json.dumps(protocol,indent=2))
        np.savez_compressed(out/'nordland_frame_indices.npz',primary_queries=frames,primary_db=np.arange(27592),winter_filenames=np.asarray(winter),summer_filenames=np.asarray(summer))
    return ds
def build(name):
    if name=='pitts-test':
        from src.dataloaders.valid.pittsburgh import PittsburghDataset
        ds=PittsburghDataset(ROOT/'datasets/pitts30k-test',transform());ds.protocol=dict(name='Native Pitts30k-test25m');return ds
    if name=='msls-val':
        from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
        ds=MapillarySLSDataset(ROOT/'datasets/msls-val',transform());ds.protocol=dict(name='Native MSLS-val25m');return ds
    assert name=='nordland';return nordland()
