from unittest.mock import Mock

import pytest
import torch

from colbert import Searcher
from colbert.infra import ColBERTConfig
from colbert.search.index_storage import IndexScorer


@pytest.mark.parametrize(
    "pids,filter_fn",
    [(None, None), ([], None), ([0], lambda ids: ids[:0])],
    ids=["retrieved", "provided", "filtered"],
)
def test_empty_candidates(pids, filter_fn):
    scorer = IndexScorer.__new__(IndexScorer)
    scorer.retrieve = Mock(return_value=(torch.empty(0, dtype=torch.int32), None))
    scorer.score_pids = Mock(side_effect=AssertionError("Scoring requires candidates"))
    searcher = Searcher.__new__(Searcher)
    searcher.config = ColBERTConfig()
    searcher.ranker = scorer
    result = searcher.dense_search(torch.ones(1, 1, 2), k=4, pids=pids, filter_fn=filter_fn)
    assert result == ([], [], [])


@pytest.mark.parametrize("k,count", [(1, 1), (2, 2), (4, 2)])
def test_ranks_match_returned_passages(k, count):
    ids = [10, 5]
    scores = [0.9, 0.6]
    searcher = Searcher.__new__(Searcher)
    searcher.config = ColBERTConfig()
    searcher.ranker = Mock()
    searcher.ranker.rank.return_value = ids, scores

    result = searcher.dense_search(torch.ones(1, 1, 2), k=k)
    assert result == (ids[:count], list(range(1, count + 1)), scores[:count])
