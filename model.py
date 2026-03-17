"""
NLP Deep Learning Model
Simulated PyTorch-style transformer components for intent classification,
slot filling, and sequence-to-sequence dialogue generation.
Demonstrates the NLP/DL patterns used in Revolut's customer assistant products.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Vocabulary & Tokenizer
# ---------------------------------------------------------------------------

class SimpleTokenizer:
    """
    Word-level tokenizer with padding and truncation.
    Production equivalent: HuggingFace tokenizer with BPE/WordPiece.
    """
    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"
    CLS_TOKEN = "<CLS>"
    SEP_TOKEN = "<SEP>"

    def __init__(self):
        self._vocab: Dict[str, int] = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            self.CLS_TOKEN: 2,
            self.SEP_TOKEN: 3,
        }
        self._id_to_token: Dict[int, str] = {v: k for k, v in self._vocab.items()}

    def build_vocab(self, corpus: List[str]) -> None:
        for text in corpus:
            for token in re.findall(r"\b\w+\b", text.lower()):
                if token not in self._vocab:
                    idx = len(self._vocab)
                    self._vocab[token] = idx
                    self._id_to_token[idx] = token

    def encode(self, text: str, max_length: int = 32) -> List[int]:
        tokens = [self.CLS_TOKEN] + re.findall(r"\b\w+\b", text.lower()) + [self.SEP_TOKEN]
        ids = [self._vocab.get(t, self._vocab[self.UNK_TOKEN]) for t in tokens]
        # Truncate
        ids = ids[:max_length]
        # Pad
        ids += [self._vocab[self.PAD_TOKEN]] * (max_length - len(ids))
        return ids

    def decode(self, ids: List[int]) -> str:
        tokens = [
            self._id_to_token.get(i, self.UNK_TOKEN)
            for i in ids
            if i not in (self._vocab[self.PAD_TOKEN], self._vocab[self.CLS_TOKEN], self._vocab[self.SEP_TOKEN])
        ]
        return " ".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)


# ---------------------------------------------------------------------------
# Scaled Dot-Product Attention (pure Python, batch=1)
# ---------------------------------------------------------------------------

def _softmax(scores: List[float]) -> List[float]:
    max_s = max(scores) if scores else 0.0
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def scaled_dot_product_attention(
    query: List[float],
    keys: List[List[float]],
    values: List[List[float]],
    mask: Optional[List[bool]] = None,
) -> List[float]:
    """
    Scaled dot-product attention.
    query: [d_k]
    keys: [seq_len, d_k]
    values: [seq_len, d_v]
    Returns: [d_v]
    """
    d_k = len(query)
    scale = math.sqrt(d_k) if d_k > 0 else 1.0
    scores = [sum(q * k for q, k in zip(query, key_vec)) / scale for key_vec in keys]
    if mask:
        scores = [s if not m else float('-inf') for s, m in zip(scores, mask)]
    weights = _softmax(scores)
    d_v = len(values[0]) if values else 0
    output = [sum(weights[i] * values[i][j] for i in range(len(weights))) for j in range(d_v)]
    return output


# ---------------------------------------------------------------------------
# Intent Classification
# ---------------------------------------------------------------------------

INTENTS = [
    "check_balance",
    "send_money",
    "block_card",
    "exchange_currency",
    "dispute_transaction",
    "view_statement",
    "change_pin",
    "contact_support",
    "unknown",
]

# Keyword patterns for simulating transformer classification
INTENT_PATTERNS: List[Tuple[str, str]] = [
    (r"balance|how much|funds|available", "check_balance"),
    (r"send|transfer|pay|payment to", "send_money"),
    (r"block|freeze|lost|stolen|card", "block_card"),
    (r"exchange|convert|forex|currency|rate", "exchange_currency"),
    (r"dispute|wrong|unauthori[sz]ed|fraud|chargeback", "dispute_transaction"),
    (r"statement|history|transactions?\s+list|past", "view_statement"),
    (r"pin|password|security code", "change_pin"),
    (r"help|support|agent|human|contact", "contact_support"),
]


@dataclass
class IntentClassificationResult:
    intent: str
    confidence: float
    all_scores: Dict[str, float]


class IntentClassifier:
    """
    Simulated transformer-based intent classifier.
    Production: fine-tuned BERT with softmax classification head.
    """

    def classify(self, text: str) -> IntentClassificationResult:
        lower = text.lower()
        scores: Dict[str, float] = {intent: 0.05 for intent in INTENTS}

        for pattern, intent in INTENT_PATTERNS:
            if re.search(pattern, lower):
                scores[intent] = scores.get(intent, 0.0) + 0.7

        # Normalize to probabilities
        total = sum(scores.values())
        scores = {k: round(v / total, 4) for k, v in scores.items()}

        best_intent = max(scores, key=lambda k: scores[k])
        return IntentClassificationResult(
            intent=best_intent,
            confidence=scores[best_intent],
            all_scores=scores,
        )


# ---------------------------------------------------------------------------
# Slot Filling
# ---------------------------------------------------------------------------

@dataclass
class SlotFillingResult:
    slots: Dict[str, str]
    text: str


class SlotFiller:
    """
    Named entity extraction for financial intents.
    Production: BERT-based token classification (NER/BIO tagging).
    """

    def extract(self, text: str, intent: str) -> SlotFillingResult:
        slots: Dict[str, str] = {}
        lower = text.lower()

        # Amount extraction
        amount_match = re.search(r"(?:£|gbp|eur|usd|€|\$)?\s*(\d+(?:\.\d{2})?)", lower)
        if amount_match:
            slots["amount"] = amount_match.group(1)

        # Currency extraction
        currency_match = re.search(r"\b(gbp|usd|eur|jpy|chf|pln)\b", lower)
        if currency_match:
            slots["currency"] = currency_match.group(1).upper()

        # Beneficiary extraction (simple heuristic)
        beneficiary_match = re.search(r"(?:to|pay)\s+([a-z]+(?:\s+[a-z]+)?)", lower)
        if beneficiary_match and intent == "send_money":
            slots["beneficiary"] = beneficiary_match.group(1).title()

        return SlotFillingResult(slots=slots, text=text)


# ---------------------------------------------------------------------------
# Sequence-to-Sequence Response Generation
# ---------------------------------------------------------------------------

RESPONSE_TEMPLATES: Dict[str, str] = {
    "check_balance": "Your current available balance is being retrieved. You can also view this in the app under Accounts.",
    "send_money": "To send {amount} to {beneficiary}, I'll need to verify your identity. Please confirm with your PIN or biometric.",
    "block_card": "I can block your card immediately. This will prevent all transactions. Shall I proceed?",
    "exchange_currency": "The current rate for {currency} is available in the Exchange section. Live rates update every 30 seconds.",
    "dispute_transaction": "To raise a dispute, I'll need the transaction date and amount. Disputes are typically resolved within 5-10 business days.",
    "view_statement": "Your transaction history is available in the Statements section. You can export PDF or CSV for up to 12 months.",
    "change_pin": "For security, PIN changes must be done through the app under Profile > Security. I cannot change your PIN directly.",
    "contact_support": "Connecting you to a support agent now. Average wait time is under 2 minutes during business hours.",
    "unknown": "I'm not sure I understood that. Could you please rephrase your question? I can help with payments, balances, cards, and more.",
}


class Seq2SeqGenerator:
    """
    Simulated seq2seq response generator.
    Production: fine-tuned GPT-2 or T5 decoder with intent conditioning.
    """

    def generate(self, intent: str, slots: Dict[str, str]) -> str:
        template = RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES["unknown"])
        try:
            return template.format(**slots)
        except KeyError:
            # Unfilled slot — return template without substitution
            return re.sub(r"\{[^}]+\}", "[information needed]", template)
