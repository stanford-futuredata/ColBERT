import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from colbert.indexing.collection_indexer import CollectionIndexer


class CollectionIndexerResumeTest(unittest.TestCase):
    def _make_indexer(self, index_path: str, nranks: int = 1, resume: bool = True):
        indexer = CollectionIndexer.__new__(CollectionIndexer)
        indexer.rank = 0
        indexer.nranks = nranks
        indexer.verbose = 0
        indexer.config = SimpleNamespace(index_path_=index_path, dim=8, resume=resume)
        indexer.saver = MagicMock()
        indexer.saver.try_load_codec.return_value = False
        return indexer

    def test_concatenate_and_split_sample_without_num_sample_embs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            torch.save(torch.ones(12, 8, dtype=torch.float16), os.path.join(tmpdir, "sample.0.pt"))
            torch.save(torch.zeros(8, 8, dtype=torch.float16), os.path.join(tmpdir, "sample.1.pt"))

            indexer = self._make_indexer(tmpdir, nranks=2)
            self.assertFalse(hasattr(indexer, "num_sample_embs"))

            sample, heldout = indexer._concatenate_and_split_sample()
            self.assertEqual(indexer.num_sample_embs, 20)
            self.assertEqual(sample.size(0) + heldout.size(0), 20)
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "sample.0.pt")))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "sample.1.pt")))

    def test_setup_resume_resamples_when_codec_and_samples_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = {
                "num_chunks": 1,
                "num_partitions": 2,
                "num_embeddings_est": 100,
                "avg_doclen_est": 10.0,
            }
            with open(os.path.join(tmpdir, "plan.json"), "w") as f:
                json.dump(plan, f)

            indexer = self._make_indexer(tmpdir, nranks=1, resume=True)
            indexer._sample_pids = MagicMock(return_value={0, 1})
            indexer._sample_embeddings = MagicMock(return_value=10.0)

            indexer.setup()
            indexer._sample_pids.assert_called_once()
            indexer._sample_embeddings.assert_called_once_with({0, 1})

    def test_setup_resume_skips_sampling_when_samples_exist(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = {
                "num_chunks": 1,
                "num_partitions": 2,
                "num_embeddings_est": 100,
                "avg_doclen_est": 10.0,
            }
            with open(os.path.join(tmpdir, "plan.json"), "w") as f:
                json.dump(plan, f)
            torch.save(torch.ones(10, 8, dtype=torch.float16), os.path.join(tmpdir, "sample.0.pt"))

            indexer = self._make_indexer(tmpdir, nranks=1, resume=True)
            indexer._sample_pids = MagicMock()
            indexer._sample_embeddings = MagicMock()

            indexer.setup()
            indexer._sample_pids.assert_not_called()
            indexer._sample_embeddings.assert_not_called()


if __name__ == "__main__":
    unittest.main()
