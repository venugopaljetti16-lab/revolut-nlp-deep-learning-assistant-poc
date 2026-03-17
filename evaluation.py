"""
Evaluation Metrics
ROUGE-1, BLEU, intent accuracy, faithfulness — as used in production NLP platforms.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


# ---------------------------------------------------------------------------
# ROUGE-1 (unigram recall/precision/F1)
# ---------------------------------------------------------------------------

@dataclass
class RougeScore:
    precision: float
    recall: float
    f1: float


def rouge1(hypothesis: str, reference: str) -> RougeScore:
    """Compute ROUGE-1 unigram overlap between hypothesis and reference."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)
    if not hyp_tokens or not ref_tokens:
        return RougeScore(0.0, 0.0, 0.0)
    hyp_set = set(hyp_tokens)
    ref_set = set(ref_tokens)
    overlap = len(hyp_set & ref_set)
    precision = round(overlap / len(hyp_set), 4)
    recall = round(overlap / len(ref_set), 4)
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    return RougeScore(precision=precision, recall=recall, f1=f1)


# ---------------------------------------------------------------------------
# BLEU (1-gram to 4-gram, brevity penalty)
# ---------------------------------------------------------------------------

def _ngrams(tokens: List[str], n: int) -> Dict[tuple, int]:
    counts: Dict[tuple, int] = {}
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i: i + n])
        counts[gram] = counts.get(gram, 0) + 1
    return counts


def bleu(hypothesis: str, reference: str, max_n: int = 4) -> float:
    """Compute corpus BLEU score up to max_n-gram."""
    hyp_tokens = _tokenize(hypothesis)
    ref_tokens = _tokenize(reference)
    if not hyp_tokens or not ref_tokens:
        return 0.0

    log_score = 0.0
    for n in range(1, max_n + 1):
        hyp_ngrams = _ngrams(hyp_tokens, n)
        ref_ngrams = _ngrams(ref_tokens, n)
        if not hyp_ngrams:
            return 0.0
        clipped = sum(min(c, ref_ngrams.get(gram, 0)) for gram, c in hyp_ngrams.items())
        total = sum(hyp_ngrams.values())
        precision = clipped / total if total > 0 else 0.0
        if precision == 0.0:
            return 0.0
        log_score += math.log(precision)

    # Brevity penalty
    bp = 1.0 if len(hyp_tokens) >= len(ref_tokens) else math.exp(1 - len(ref_tokens) / len(hyp_tokens))
    return round(bp * math.exp(log_score / max_n), 4)


# ---------------------------------------------------------------------------
# Intent Accuracy
# ---------------------------------------------------------------------------

def intent_accuracy(predictions: List[str], ground_truth: List[str]) -> float:
    """Fraction of intent predictions matching ground truth."""
    if not predictions or len(predictions) != len(ground_truth):
        return 0.0
    correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
    return round(correct / len(predictions), 4)


# ---------------------------------------------------------------------------
# Faithfulness (context overlap proxy)
# ---------------------------------------------------------------------------

def faithfulness_score(response: str, context: str) -> float:
    """
    Fraction of response tokens found in the context.
    NLI-based proxy — production: cross-encoder faithfulness model.
    """
    resp_tokens = set(_tokenize(response))
    ctx_tokens = set(_tokenize(context))
    if not resp_tokens:
        return 0.0
    overlap = len(resp_tokens & ctx_tokens)
    return round(overlap / len(resp_tokens), 4)


# ---------------------------------------------------------------------------
# Evaluation Report
# ---------------------------------------------------------------------------

@dataclass
class EvaluationReport:
    n_samples: int
    intent_accuracy: float
    mean_rouge1_f1: float
    mean_bleu: float
    mean_faithfulness: float

    def to_dict(self) -> dict:
        return {
            "n_samples": self.n_samples,
            "intent_accuracy": self.intent_accuracy,
            "mean_rouge1_f1": self.mean_rouge1_f1,
            "mean_bleu": self.mean_bleu,
            "mean_faithfulness": self.mean_faithfulness,
        }


def evaluate_batch(
    utterances: List[str],
    predicted_intents: List[str],
    true_intents: List[str],
    generated_responses: List[str],
    reference_responses: List[str],
    contexts: Optional[List[str]] = None,
) -> EvaluationReport:
    """Run full evaluation over a batch of dialogue samples."""
    n = len(utterances)
    acc = intent_accuracy(predicted_intents, true_intents)
    rouge_scores = [rouge1(g, r).f1 for g, r in zip(generated_responses, reference_responses)]
    bleu_scores = [bleu(g, r) for g, r in zip(generated_responses, reference_responses)]
    faith_scores = []
    if contexts:
        faith_scores = [faithfulness_score(g, c) for g, c in zip(generated_responses, contexts)]
    return EvaluationReport(
        n_samples=n,
        intent_accuracy=acc,
        mean_rouge1_f1=round(sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0, 4),
        mean_bleu=round(sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0, 4),
        mean_faithfulness=round(sum(faith_scores) / len(faith_scores) if faith_scores else 0.0, 4),
    )
