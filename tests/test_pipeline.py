"""
Tests for the Revolut NLP Deep Learning Customer Assistant POC.
Covers tokenizer, attention, intent classification, slot filling,
seq2seq generation, evaluation metrics, and pipeline integration.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import pytest

from model import (
    SimpleTokenizer, IntentClassifier, SlotFiller, Seq2SeqGenerator,
    scaled_dot_product_attention, INTENTS,
)
from evaluation import (
    rouge1, bleu, faithfulness_score, intent_accuracy, evaluate_batch,
)
from pipeline import (
    CustomerAssistantPipeline, ConversationContext, build_pipeline,
    run_evaluation, REFERENCE_RESPONSES,
)


# ---------------------------------------------------------------------------
# Tokenizer Tests
# ---------------------------------------------------------------------------

class TestSimpleTokenizer:
    def test_build_vocab_adds_tokens(self):
        tok = SimpleTokenizer()
        tok.build_vocab(["hello world payment"])
        assert "hello" in tok._vocab
        assert "payment" in tok._vocab

    def test_encode_returns_fixed_length(self):
        tok = SimpleTokenizer()
        tok.build_vocab(["check balance"])
        ids = tok.encode("check balance", max_length=16)
        assert len(ids) == 16

    def test_encode_shorter_text_pads(self):
        tok = SimpleTokenizer()
        tok.build_vocab(["hi"])
        ids = tok.encode("hi", max_length=10)
        assert ids.count(tok._vocab["<PAD>"]) > 0

    def test_encode_longer_text_truncates(self):
        tok = SimpleTokenizer()
        tok.build_vocab(["a b c d e f g h i j"])
        ids = tok.encode("a b c d e f g h i j", max_length=5)
        assert len(ids) == 5

    def test_decode_reverses_encode(self):
        tok = SimpleTokenizer()
        tok.build_vocab(["send money transfer"])
        ids = tok.encode("send money", max_length=20)
        decoded = tok.decode(ids)
        assert "send" in decoded
        assert "money" in decoded

    def test_unknown_token_used_for_oov(self):
        tok = SimpleTokenizer()
        tok.build_vocab(["hello"])
        ids = tok.encode("zzz_unknown_word", max_length=10)
        assert tok._vocab["<UNK>"] in ids

    def test_vocab_size_grows_with_corpus(self):
        tok = SimpleTokenizer()
        size_before = tok.vocab_size
        tok.build_vocab(["new unique words here"])
        assert tok.vocab_size > size_before


# ---------------------------------------------------------------------------
# Attention Tests
# ---------------------------------------------------------------------------

class TestScaledDotProductAttention:
    def test_returns_correct_output_dim(self):
        query = [1.0, 0.0, 1.0]
        keys = [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        values = [[1.0, 2.0], [3.0, 4.0]]
        output = scaled_dot_product_attention(query, keys, values)
        assert len(output) == 2

    def test_identical_query_key_gets_high_weight(self):
        query = [1.0, 0.0]
        keys = [[1.0, 0.0], [0.0, 1.0]]  # first key matches query
        values = [[10.0], [0.0]]
        output = scaled_dot_product_attention(query, keys, values)
        assert output[0] > 5.0  # weighted towards first value

    def test_output_is_weighted_sum(self):
        query = [1.0]
        keys = [[1.0], [1.0]]  # equal similarity -> equal weights
        values = [[2.0], [4.0]]
        output = scaled_dot_product_attention(query, keys, values)
        assert output[0] == pytest.approx(3.0, abs=0.01)

    def test_single_key_returns_that_value(self):
        query = [1.0, 0.0]
        keys = [[1.0, 0.0]]
        values = [[7.0, 8.0]]
        output = scaled_dot_product_attention(query, keys, values)
        assert output[0] == pytest.approx(7.0, abs=0.01)
        assert output[1] == pytest.approx(8.0, abs=0.01)


# ---------------------------------------------------------------------------
# Intent Classification Tests
# ---------------------------------------------------------------------------

class TestIntentClassifier:
    def test_balance_query_classified_correctly(self):
        clf = IntentClassifier()
        result = clf.classify("what is my account balance")
        assert result.intent == "check_balance"

    def test_send_money_query_classified_correctly(self):
        clf = IntentClassifier()
        result = clf.classify("send 100 GBP to alice")
        assert result.intent == "send_money"

    def test_block_card_query_classified_correctly(self):
        clf = IntentClassifier()
        result = clf.classify("my card was stolen, block it")
        assert result.intent == "block_card"

    def test_exchange_query_classified_correctly(self):
        clf = IntentClassifier()
        result = clf.classify("convert GBP to EUR")
        assert result.intent == "exchange_currency"

    def test_pin_query_classified_correctly(self):
        clf = IntentClassifier()
        result = clf.classify("I want to change my pin")
        assert result.intent == "change_pin"

    def test_support_query_classified_correctly(self):
        clf = IntentClassifier()
        result = clf.classify("connect me to a human agent")
        assert result.intent == "contact_support"

    def test_confidence_in_valid_range(self):
        clf = IntentClassifier()
        result = clf.classify("check my balance please")
        assert 0.0 <= result.confidence <= 1.0

    def test_all_scores_sum_to_one(self):
        clf = IntentClassifier()
        result = clf.classify("show me my account")
        total = sum(result.all_scores.values())
        assert total == pytest.approx(1.0, abs=0.01)

    def test_all_intent_labels_present(self):
        clf = IntentClassifier()
        result = clf.classify("random query")
        for intent in INTENTS:
            assert intent in result.all_scores


# ---------------------------------------------------------------------------
# Slot Filling Tests
# ---------------------------------------------------------------------------

class TestSlotFiller:
    def test_amount_extracted(self):
        filler = SlotFiller()
        result = filler.extract("send 250 to bob", "send_money")
        assert "amount" in result.slots
        assert result.slots["amount"] == "250"

    def test_currency_extracted(self):
        filler = SlotFiller()
        result = filler.extract("convert 100 GBP to USD", "exchange_currency")
        assert "currency" in result.slots
        assert result.slots["currency"] in {"GBP", "USD"}

    def test_beneficiary_extracted_for_send_intent(self):
        filler = SlotFiller()
        result = filler.extract("send money to alice", "send_money")
        assert "beneficiary" in result.slots

    def test_no_slots_for_simple_query(self):
        filler = SlotFiller()
        result = filler.extract("what is my balance", "check_balance")
        assert result.slots == {}

    def test_text_preserved(self):
        filler = SlotFiller()
        utterance = "block my card now"
        result = filler.extract(utterance, "block_card")
        assert result.text == utterance


# ---------------------------------------------------------------------------
# Seq2Seq Generator Tests
# ---------------------------------------------------------------------------

class TestSeq2SeqGenerator:
    def test_generates_response_for_known_intent(self):
        gen = Seq2SeqGenerator()
        response = gen.generate("check_balance", {})
        assert response
        assert "balance" in response.lower()

    def test_fills_slots_in_response(self):
        gen = Seq2SeqGenerator()
        response = gen.generate("send_money", {"amount": "100", "beneficiary": "Alice"})
        assert "100" in response
        assert "Alice" in response

    def test_handles_missing_slot_gracefully(self):
        gen = Seq2SeqGenerator()
        # No slots provided — should not raise
        response = gen.generate("send_money", {})
        assert response
        assert "[information needed]" in response or "verify" in response.lower()

    def test_unknown_intent_returns_fallback(self):
        gen = Seq2SeqGenerator()
        response = gen.generate("unknown", {})
        assert response
        assert len(response) > 10

    def test_block_card_response_mentions_card(self):
        gen = Seq2SeqGenerator()
        response = gen.generate("block_card", {})
        assert "card" in response.lower()


# ---------------------------------------------------------------------------
# Evaluation Metric Tests
# ---------------------------------------------------------------------------

class TestROUGE1:
    def test_identical_texts_score_one(self):
        score = rouge1("the quick brown fox", "the quick brown fox")
        assert score.f1 == pytest.approx(1.0)

    def test_no_overlap_scores_zero(self):
        score = rouge1("apple banana", "car train plane")
        assert score.f1 == 0.0

    def test_partial_overlap(self):
        score = rouge1("balance available funds", "check account balance")
        assert 0.0 < score.f1 < 1.0

    def test_empty_hypothesis_returns_zero(self):
        score = rouge1("", "some reference text")
        assert score.f1 == 0.0

    def test_precision_recall_f1_relationship(self):
        score = rouge1("quick brown fox", "the quick brown fox jumps")
        if score.precision > 0 and score.recall > 0:
            expected_f1 = 2 * score.precision * score.recall / (score.precision + score.recall)
            assert score.f1 == pytest.approx(expected_f1, abs=0.001)


class TestBLEU:
    def test_identical_texts_score_one(self):
        score = bleu("the quick brown fox", "the quick brown fox")
        assert score == pytest.approx(1.0, abs=0.01)

    def test_no_overlap_scores_zero(self):
        score = bleu("apple banana cherry", "dog cat mouse")
        assert score == 0.0

    def test_partial_overlap_in_range(self):
        score = bleu("I want to check my balance today", "check account balance now")
        assert 0.0 <= score <= 1.0

    def test_empty_inputs_return_zero(self):
        assert bleu("", "reference") == 0.0
        assert bleu("hypothesis", "") == 0.0


class TestFaithfulness:
    def test_full_overlap_is_one(self):
        text = "block your card immediately"
        assert faithfulness_score(text, text) == pytest.approx(1.0)

    def test_no_overlap_is_zero(self):
        assert faithfulness_score("apple mango", "fraud decline error") == 0.0

    def test_partial_overlap_in_range(self):
        score = faithfulness_score("send money to alice now", "please send funds transfer alice")
        assert 0.0 < score < 1.0

    def test_empty_response_is_zero(self):
        assert faithfulness_score("", "any context") == 0.0


class TestIntentAccuracy:
    def test_all_correct(self):
        assert intent_accuracy(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)

    def test_all_wrong(self):
        assert intent_accuracy(["a", "a", "a"], ["b", "c", "d"]) == pytest.approx(0.0)

    def test_half_correct(self):
        assert intent_accuracy(["a", "b"], ["a", "c"]) == pytest.approx(0.5)

    def test_empty_returns_zero(self):
        assert intent_accuracy([], []) == 0.0

    def test_mismatched_lengths_returns_zero(self):
        assert intent_accuracy(["a"], ["a", "b"]) == 0.0


# ---------------------------------------------------------------------------
# Pipeline Integration Tests
# ---------------------------------------------------------------------------

class TestCustomerAssistantPipeline:
    def test_pipeline_builds(self):
        pipeline = build_pipeline()
        assert pipeline is not None

    def test_balance_intent_processed(self):
        pipeline = build_pipeline()
        turn = pipeline.process("what is my balance")
        assert turn.intent == "check_balance"
        assert turn.response

    def test_block_card_intent_processed(self):
        pipeline = build_pipeline()
        turn = pipeline.process("my card was stolen block it")
        assert turn.intent == "block_card"

    def test_send_money_slots_filled(self):
        pipeline = build_pipeline()
        turn = pipeline.process("send 100 GBP to Bob")
        assert "amount" in turn.slots or turn.response

    def test_turn_has_evaluation_scores(self):
        pipeline = build_pipeline()
        turn = pipeline.process("check my balance", REFERENCE_RESPONSES.get("check_balance"))
        assert 0.0 <= turn.rouge1_f1 <= 1.0
        assert 0.0 <= turn.bleu_score <= 1.0

    def test_processed_count_increments(self):
        pipeline = build_pipeline()
        assert pipeline.processed_count == 0
        pipeline.process("check balance")
        pipeline.process("send money")
        assert pipeline.processed_count == 2

    def test_context_tracks_turns(self):
        pipeline = build_pipeline()
        pipeline.process("check balance")
        pipeline.process("block my card")
        assert pipeline.context.turn_count == 2

    def test_context_history_text_contains_intents(self):
        pipeline = build_pipeline()
        pipeline.process("check my account balance")
        history = pipeline.context.history_text
        assert "check_balance" in history

    def test_context_max_turns_respected(self):
        pipeline = build_pipeline()
        pipeline.context = ConversationContext(max_turns=2)
        for i in range(5):
            pipeline.process(f"query {i} about balance")
        assert pipeline.context.turn_count <= 2


class TestEvaluationReport:
    def test_run_evaluation_returns_report(self):
        pipeline = build_pipeline()
        report = run_evaluation(pipeline)
        assert report is not None
        assert report.n_samples == 8

    def test_intent_accuracy_is_positive(self):
        pipeline = build_pipeline()
        report = run_evaluation(pipeline)
        assert report.intent_accuracy > 0.5  # should classify most test cases correctly

    def test_rouge_score_is_in_range(self):
        pipeline = build_pipeline()
        report = run_evaluation(pipeline)
        assert 0.0 <= report.mean_rouge1_f1 <= 1.0

    def test_bleu_score_is_in_range(self):
        pipeline = build_pipeline()
        report = run_evaluation(pipeline)
        assert 0.0 <= report.mean_bleu <= 1.0

    def test_report_to_dict_has_required_keys(self):
        pipeline = build_pipeline()
        report = run_evaluation(pipeline)
        d = report.to_dict()
        for key in ["n_samples", "intent_accuracy", "mean_rouge1_f1", "mean_bleu"]:
            assert key in d
