import json
from types import SimpleNamespace

import pytest
import torch

from colbert import IndexUpdater
from colbert.indexing.codecs.residual_embeddings import ResidualEmbeddings
from colbert.indexing.utils import optimize_ivf
from colbert.search.index_loader import IndexLoader


@pytest.mark.parametrize("pid", [0, 1])
def test_remove_passage_from_padded_ivf(tmp_path, pid):
    doclens = [2, 1, 2, 1]
    codes = torch.tensor([0, 1, 0, 1, 0, 2])
    residuals = torch.arange(6, dtype=torch.uint8).reshape(-1, 1)
    (tmp_path / "doclens.0.json").write_text(json.dumps(doclens))
    chunk = dict(passage_offset=0, num_passages=4, embedding_offset=0, num_embeddings=6)
    config = dict(dim=8, nbits=1, total_visible_gpus=0)
    (tmp_path / "0.metadata.json").write_text(json.dumps(chunk))
    (tmp_path / "metadata.json").write_text(
        json.dumps(dict(num_chunks=1, num_embeddings=6, config=config))
    )
    ResidualEmbeddings(codes, residuals).save(tmp_path / "0")
    torch.save(torch.eye(3, 8), tmp_path / "centroids.pt")
    torch.save(torch.tensor(0.5), tmp_path / "avg_residual.pt")
    torch.save((torch.tensor([0.0]), torch.tensor([-0.5, 0.5])), tmp_path / "buckets.pt")
    ivf, lengths = optimize_ivf(codes.argsort(), codes.bincount(), tmp_path)
    assert ivf.numel() > lengths.sum()

    searcher = SimpleNamespace(index=tmp_path, ranker=IndexLoader(tmp_path, use_gpu=False))
    updater = IndexUpdater(None, searcher)
    updater.remove([pid])
    updater.persist_to_disk()

    reloaded = IndexLoader(tmp_path, use_gpu=False)
    start = sum(doclens[:pid])
    keep = list(range(start)) + list(range(start + doclens[pid], sum(doclens)))
    doclens[pid] = 0
    assert reloaded.doclens.tolist() == doclens
    assert reloaded.num_embeddings == len(keep)
    assert torch.equal(reloaded.embeddings.codes[:len(keep)], codes[keep])
    assert torch.equal(reloaded.embeddings.residuals[:len(keep)], residuals[keep])
    postings, mask = reloaded.ivf.as_padded_tensor()
    assert pid not in postings[mask].tolist()
