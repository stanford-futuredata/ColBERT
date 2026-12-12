import torch

from colbert.infra import ColBERTConfig
from colbert.modeling.checkpoint import Checkpoint


def test_flatten_documents_without_batch_size():
    checkpoint = Checkpoint("colbert-ir/colbertv2.0", colbert_config=ColBERTConfig())
    docs = ["A longer passage, with punctuation.", "One.", "Another short passage."]
    input_ids, _ = checkpoint.doc_tokenizer.tensorize(docs)

    for bsize in (None, 1):
        per_document = checkpoint.docFromText(docs, keep_dims=False, bsize=bsize)
        if bsize is not None:
            (per_document,) = per_document
        embeddings, lengths, tokens = checkpoint.docFromText(
            docs, bsize=bsize, keep_dims="flatten", pool_factor=None,
            return_tokens=True, to_cpu=True,
        )

        assert lengths == [len(doc) for doc in per_document]
        torch.testing.assert_close(embeddings, torch.cat(per_document))
        torch.testing.assert_close(torch.stack(tokens), input_ids)
