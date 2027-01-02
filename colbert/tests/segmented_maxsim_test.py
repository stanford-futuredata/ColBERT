import unittest
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

from colbert.modeling.colbert import ColBERT, colbert_score, colbert_score_packed


class SegmentedMaxSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ColBERT.try_load_torch_extensions(use_gpu=False)
        cls.config = SimpleNamespace(total_visible_gpus=0, interaction="colbert")

    def test_negative_maximum_changes_ranking(self):
        query = torch.eye(3)[:2].unsqueeze(0)
        docs = torch.tensor([[-0.8, 0.6, 0.0], [0.5, 0.0, 0.75 ** 0.5]])
        scores = colbert_score_packed(query, docs, torch.tensor([1, 1]), self.config)

        # Clipping the first token's -0.8 to zero would rank document 0 first.
        torch.testing.assert_close(scores, torch.tensor([-0.2, 0.5]))
        self.assertEqual(scores.argmax().item(), 1)

    def test_packed_scores_match_padded_scores(self):
        query = torch.eye(2).unsqueeze(0)
        docs = [
            torch.tensor([[-0.9, -0.5], [-0.3, -0.8]]),
            torch.tensor([[0.0, 0.4]]),
            torch.tensor([[-0.6, 0.1], [-0.7, 0.2], [-0.8, 0.3]]),
        ]
        lengths = torch.tensor([len(doc) for doc in docs])
        padded = pad_sequence(docs, batch_first=True)
        mask = torch.arange(padded.size(1)) < lengths.unsqueeze(1)
        expected = colbert_score(query, padded, mask, self.config)
        actual = colbert_score_packed(query, torch.cat(docs), lengths, self.config)
        torch.testing.assert_close(actual, expected)

    def test_empty_segments_still_contribute_zero(self):
        scores = torch.tensor([[0.2, 0.5], [0.4, 0.1]])
        actual = ColBERT.segmented_maxsim(scores, torch.tensor([0, 2, 0]))
        torch.testing.assert_close(actual, torch.tensor([0.0, 0.9, 0.0]))
