"""Beam search of the team's attention LSTM (attention_beam.py, at the repository root)."""

from __future__ import annotations

import importlib
import itertools
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
START, END = 1, 2


@pytest.fixture
def beam(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT))
    return importlib.import_module("attention_beam")


def _model(beam: ModuleType, vocab_size: int, *, use_attention: bool = True) -> Any:
    torch.manual_seed(0)
    model = beam.AttentionCaptioner(
        vocab_size,
        feat_dim=8,
        emb_dim=4,
        hidden=6,
        att_dim=5,
        dropout=0.0,
        use_attention=use_attention,
    )
    # Sharper distributions than the default init, so that greedy and beam disagree.
    with torch.no_grad():
        model.fc.weight.mul_(8.0)
    return model.eval()


def _until_end(tokens: list[int]) -> list[int]:
    return tokens[: tokens.index(END) + 1] if END in tokens else tokens


def _logprob(model: Any, feats: torch.Tensor, tokens: list[int]) -> float:
    """Log-probability of a sequence by teacher forcing (feats: [1, R, D])."""
    h, c = model.init_state(feats)
    word, total = torch.tensor([START]), 0.0
    with torch.no_grad():
        for token in tokens:
            logits, h, c, _ = model.step(feats, word, h, c)
            total += torch.log_softmax(logits, dim=1)[0, token].item()
            word = torch.tensor([token])
    return total


@pytest.mark.parametrize("use_attention", [True, False])
def test_beam_of_one_is_the_greedy_decoder(beam: ModuleType, use_attention: bool) -> None:
    model = _model(beam, 9, use_attention=use_attention)
    feats = torch.randn(4, 3, 8)
    greedy, _ = model.greedy(feats, START, END, max_len=6)
    tokens, _, _ = beam.beam_search(model, feats, START, END, beam_size=1, max_len=6)
    for expected, got in zip(greedy.tolist(), tokens[:, 0].tolist(), strict=True):
        assert _until_end(got) == _until_end(expected)


@pytest.mark.parametrize("use_attention", [True, False])
def test_a_wide_enough_beam_finds_the_most_probable_caption(
    beam: ModuleType, use_attention: bool
) -> None:
    vocab_size, max_len = 5, 3
    model = _model(beam, vocab_size, use_attention=use_attention)
    feats = torch.randn(3, 3, 8)
    # With vocab_size ** (max_len - 1) hypotheses, nothing is ever pruned: the search is exact.
    tokens, logprobs, scores = beam.beam_search(
        model,
        feats,
        START,
        END,
        beam_size=vocab_size ** (max_len - 1),
        max_len=max_len,
        length_penalty=0.0,
    )
    assert torch.equal(logprobs, scores)
    for b in range(feats.size(0)):
        image = feats[b : b + 1]
        captions = {
            tuple(_until_end(list(sequence)))
            for sequence in itertools.product(range(vocab_size), repeat=max_len)
        }
        best = max(_logprob(model, image, list(caption)) for caption in captions)
        assert logprobs[b, 0].item() == pytest.approx(best, abs=1e-4)
        found = _until_end(tokens[b, 0].tolist())
        assert _logprob(model, image, found) == pytest.approx(best, abs=1e-4)


def test_candidates_are_distinct_sorted_and_scored(beam: ModuleType) -> None:
    model = _model(beam, 12)
    feats = torch.randn(2, 3, 8)
    tokens, logprobs, scores = beam.beam_search(
        model, feats, START, END, beam_size=4, max_len=7, length_penalty=1.0
    )
    assert tokens.shape[:2] == (2, 4)
    assert torch.all(scores[:, :-1] >= scores[:, 1:])
    for b in range(2):
        captions = [tuple(_until_end(t)) for t in tokens[b].tolist()]
        assert len(set(captions)) == 4
        for caption, logprob, score in zip(captions, logprobs[b], scores[b], strict=True):
            assert _logprob(model, feats[b : b + 1], list(caption)) == pytest.approx(
                logprob.item(), abs=1e-4
            )
            assert score.item() == pytest.approx(logprob.item() / len(caption), abs=1e-5)
