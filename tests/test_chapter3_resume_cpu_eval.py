import numpy as np
import pytest
import torch

from scripts.chapter3_resume_cpu_eval import cpu_retrieve, load_shards, paths
from scripts.train_slgd import sha, write


def test_chunked_cpu_search_matches_exhaustive_dot_product():
    x = torch.nn.functional.normalize(torch.rand(93, 32, generator=torch.Generator().manual_seed(42)))
    gt = [[0, i] for i in range(23)]
    reference = (x[70:] @ x[:70].T).topk(20).indices.tolist()
    r = cpu_retrieve(x.numpy(), 70, gt, query_chunk=7)
    assert r['predictions'] == reference
    assert r['outcomes'] == [row[0] in valid for row, valid in zip(reference, gt)]


def test_shard_resume_rejects_modified_bytes(tmp_path):
    data, marker = paths(tmp_path, 0)
    x = np.zeros((2, 12288),dtype=np.float32)
    x[:,0] = 1.
    np.save(data,x)
    assert load_shards(tmp_path,2) == 0
    write(marker,dict(start=0,count=2,sha256=sha(data)))
    recovered = np.empty_like(x)
    assert load_shards(tmp_path,2,recovered)==2
    np.testing.assert_array_equal(x,recovered)
    data.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Bad sealed shard'):
        load_shards(tmp_path,2)
