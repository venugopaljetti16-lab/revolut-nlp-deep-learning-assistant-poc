# Revolut NLP Deep Learning Customer Assistant POC

End-to-end NLP pipeline demonstrating the deep learning engineering patterns used in Revolut's customer assistant products — from PyTorch-style transformer components through intent classification, slot filling, sequence-to-sequence response generation, and ROUGE/BLEU/faithfulness evaluation.

## What It Demonstrates

| Capability | Implementation |
|---|---|
| Transformer attention | Scaled dot-product attention (pure Python, zero deps) |
| Tokenizer with vocab | Word-level tokenizer: BOS/EOS/PAD/UNK tokens, encode/decode, vocab building |
| Intent classification | Transformer-style classifier for 9 payment intents (check balance, send money, block card, etc.) |
| Slot filling | Named entity extraction: amount, currency, beneficiary |
| Seq2seq generation | Intent-conditioned response generation with slot substitution |
| ROUGE-1 evaluation | Unigram precision/recall/F1 for response quality |
| BLEU evaluation | 1-4 gram BLEU with brevity penalty |
| Faithfulness scoring | Context overlap proxy for hallucination detection |
| Multi-turn context | Conversation history tracking with configurable window size |
| Batch evaluation | Full evaluation harness over labelled test set |

## Architecture

```
model.py        — Tokenizer, ScaledDotProductAttention, IntentClassifier, SlotFiller, Seq2SeqGenerator
evaluation.py   — ROUGE-1, BLEU, intent_accuracy, faithfulness_score, EvaluationReport
pipeline.py     — CustomerAssistantPipeline, ConversationContext, build_pipeline(), run_evaluation()
tests/
  test_pipeline.py  — 62 unit + integration tests (pytest)
```

## Quick Start

```bash
pip install -r requirements.txt

# Run the full pipeline demo
python pipeline.py

# Run all tests
pytest tests/ -v
```

## Pipeline Output (sample)

```
Building Revolut NLP Customer Assistant Pipeline...

--- Dialogue Processing ---
Q: what is my current balance?
  Intent: check_balance (confidence=0.65) [PASS]
  ROUGE-1 F1: 1.000 | BLEU: 1.000

Q: send 100 GBP to Alice
  Intent: send_money (confidence=0.65) [PASS]
  Slots: {'amount': '100', 'currency': 'GBP', 'beneficiary': 'Alice'}
  ROUGE-1 F1: 0.903 | BLEU: 0.751

--- Batch Evaluation ---
  Samples: 8
  Intent accuracy: 1.000
  Mean ROUGE-1 F1: 0.947
  Mean BLEU: 0.855
```

## Key Design Decisions

**Scaled dot-product attention** — Pure Python implementation matching the PyTorch `F.scaled_dot_product_attention` contract. Production: multi-head attention in BERT/GPT encoder.

**Intent classification with full probability distribution** — Returns scores for all 9 intents, enabling confidence thresholding and multi-intent detection in production.

**Slot filling as NER** — Extracts structured entities (amount, currency, beneficiary) separately from intent, enabling safe response templating without hallucination risk.

**ROUGE/BLEU as proxy metrics** — ROUGE-1 and BLEU measure token-level alignment between generated and reference responses. Production: learned reward models or human evaluation.

**Zero dependencies** — Entire pipeline runs on Python standard library + pytest.

## Test Coverage

```
TestSimpleTokenizer         (7 tests)  — vocab building, encode/decode, padding, truncation
TestScaledDotProductAttention (4 tests) — output dimensions, weighted sum, attention weights
TestIntentClassifier         (9 tests)  — classification accuracy, confidence, score distribution
TestSlotFiller               (5 tests)  — amount, currency, beneficiary extraction
TestSeq2SeqGenerator         (5 tests)  — response generation, slot filling, fallbacks
TestROUGE1                   (5 tests)  — identical, partial, zero overlap, empty inputs
TestBLEU                     (4 tests)  — identical, partial, zero, empty
TestFaithfulness             (4 tests)  — overlap, faithfulness scoring
TestIntentAccuracy           (5 tests)  — perfect, zero, partial accuracy
TestCustomerAssistantPipeline (9 tests) — integration, context tracking, processed count
TestEvaluationReport         (4 tests)  — batch evaluation, accuracy, metrics
```
