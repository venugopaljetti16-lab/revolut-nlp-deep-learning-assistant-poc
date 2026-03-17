"""
Revolut NLP Customer Assistant Pipeline
Wires together tokenizer, intent classification, slot filling,
seq2seq response generation, and ROUGE/BLEU/faithfulness evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from model import (
    SimpleTokenizer, IntentClassifier, SlotFiller, Seq2SeqGenerator,
    IntentClassificationResult, SlotFillingResult, scaled_dot_product_attention,
)
from evaluation import rouge1, bleu, faithfulness_score, evaluate_batch, EvaluationReport


# ---------------------------------------------------------------------------
# Dialogue Turn
# ---------------------------------------------------------------------------

@dataclass
class DialogueTurn:
    utterance: str
    intent: str
    confidence: float
    slots: Dict[str, str]
    response: str
    rouge1_f1: float
    bleu_score: float


# ---------------------------------------------------------------------------
# Conversation Context
# ---------------------------------------------------------------------------

class ConversationContext:
    """Tracks multi-turn dialogue state."""

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self._turns: List[DialogueTurn] = []

    def add_turn(self, turn: DialogueTurn) -> None:
        self._turns.append(turn)
        if len(self._turns) > self.max_turns:
            self._turns.pop(0)

    @property
    def history_text(self) -> str:
        return " ".join(f"[{t.intent}] {t.utterance}" for t in self._turns)

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    def clear(self) -> None:
        self._turns.clear()


# ---------------------------------------------------------------------------
# Customer Assistant Pipeline
# ---------------------------------------------------------------------------

REFERENCE_RESPONSES: Dict[str, str] = {
    "check_balance": "Your current available balance is being retrieved. You can also view this in the app under Accounts.",
    "send_money": "To send money, I'll need to verify your identity. Please confirm with your PIN or biometric.",
    "block_card": "I can block your card immediately. This will prevent all transactions. Shall I proceed?",
    "exchange_currency": "The current rate is available in the Exchange section. Live rates update every 30 seconds.",
    "dispute_transaction": "To raise a dispute, I'll need the transaction date and amount. Disputes are resolved within 5-10 business days.",
    "view_statement": "Your transaction history is available in the Statements section. You can export PDF or CSV for up to 12 months.",
    "change_pin": "For security, PIN changes must be done through the app under Profile > Security.",
    "contact_support": "Connecting you to a support agent now. Average wait time is under 2 minutes.",
    "unknown": "I'm not sure I understood that. Could you please rephrase your question?",
}


class CustomerAssistantPipeline:
    """
    End-to-end NLP pipeline for Revolut customer service assistant.

    Steps:
    1. Tokenize utterance
    2. Intent classification (transformer classifier)
    3. Slot filling (named entity extraction)
    4. Response generation (seq2seq with intent conditioning)
    5. Evaluation (ROUGE-1, BLEU, faithfulness vs reference)
    """

    def __init__(self):
        self.tokenizer = SimpleTokenizer()
        self.classifier = IntentClassifier()
        self.slot_filler = SlotFiller()
        self.generator = Seq2SeqGenerator()
        self.context = ConversationContext()
        self._processed = 0

        # Build tokenizer vocab from training utterances
        training_utterances = [
            "what is my balance", "show me my funds",
            "send 100 to john", "transfer money",
            "block my card", "my card was stolen",
            "convert gbp to eur", "exchange currency",
            "dispute transaction", "unauthorized charge",
            "view statement", "transaction history",
            "change pin", "reset password",
            "contact support", "speak to agent",
        ]
        self.tokenizer.build_vocab(training_utterances)

    def process(self, utterance: str, reference_response: Optional[str] = None) -> DialogueTurn:
        """Process a single dialogue turn end-to-end."""
        self._processed += 1

        # Step 1: Tokenize
        token_ids = self.tokenizer.encode(utterance)

        # Step 2: Intent classification
        intent_result: IntentClassificationResult = self.classifier.classify(utterance)

        # Step 3: Slot filling
        slot_result: SlotFillingResult = self.slot_filler.extract(utterance, intent_result.intent)

        # Step 4: Response generation
        response = self.generator.generate(intent_result.intent, slot_result.slots)

        # Step 5: Evaluation
        ref = reference_response or REFERENCE_RESPONSES.get(intent_result.intent, "")
        rouge_score = rouge1(response, ref).f1 if ref else 0.0
        bleu_score_val = bleu(response, ref) if ref else 0.0

        turn = DialogueTurn(
            utterance=utterance,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            slots=slot_result.slots,
            response=response,
            rouge1_f1=rouge_score,
            bleu_score=bleu_score_val,
        )
        self.context.add_turn(turn)
        return turn

    @property
    def processed_count(self) -> int:
        return self._processed


def build_pipeline() -> CustomerAssistantPipeline:
    return CustomerAssistantPipeline()


def run_evaluation(pipeline: CustomerAssistantPipeline) -> EvaluationReport:
    """Run evaluation over a test set of dialogue samples."""
    test_cases = [
        ("what is my account balance", "check_balance"),
        ("I want to send 50 to sarah", "send_money"),
        ("please block my lost card", "block_card"),
        ("convert 200 gbp to eur", "exchange_currency"),
        ("I see an unauthorized transaction on my account", "dispute_transaction"),
        ("show me my past transactions", "view_statement"),
        ("I need to change my pin", "change_pin"),
        ("connect me to a human agent", "contact_support"),
    ]
    utterances, true_intents, predicted_intents, generated, references = [], [], [], [], []
    for utterance, true_intent in test_cases:
        turn = pipeline.process(utterance, REFERENCE_RESPONSES.get(true_intent, ""))
        utterances.append(utterance)
        true_intents.append(true_intent)
        predicted_intents.append(turn.intent)
        generated.append(turn.response)
        references.append(REFERENCE_RESPONSES.get(true_intent, ""))
    return evaluate_batch(utterances, predicted_intents, true_intents, generated, references)


if __name__ == "__main__":
    print("Building Revolut NLP Customer Assistant Pipeline...")
    pipeline = build_pipeline()

    test_utterances = [
        ("what is my current balance?", "check_balance"),
        ("send 100 GBP to Alice", "send_money"),
        ("my card was stolen, block it now", "block_card"),
        ("convert 500 euros to pounds", "exchange_currency"),
        ("I see a suspicious transaction I didn't make", "dispute_transaction"),
        ("show me my last 30 transactions", "view_statement"),
        ("I want to change my pin", "change_pin"),
        ("I need to speak to a human", "contact_support"),
        ("something is weird with my account lol", "unknown"),
    ]

    print("\n--- Dialogue Processing ---")
    for utterance, expected_intent in test_utterances:
        turn = pipeline.process(utterance)
        match = "PASS" if turn.intent == expected_intent else "MISS"
        print(f"\nQ: {utterance}")
        print(f"  Intent: {turn.intent} (confidence={turn.confidence:.2f}) [{match}]")
        if turn.slots:
            print(f"  Slots: {turn.slots}")
        print(f"  Response: {turn.response[:80]}...")
        print(f"  ROUGE-1 F1: {turn.rouge1_f1:.3f} | BLEU: {turn.bleu_score:.3f}")

    print("\n--- Batch Evaluation ---")
    pipeline2 = build_pipeline()
    report = run_evaluation(pipeline2)
    print(f"  Samples: {report.n_samples}")
    print(f"  Intent accuracy: {report.intent_accuracy:.3f}")
    print(f"  Mean ROUGE-1 F1: {report.mean_rouge1_f1:.3f}")
    print(f"  Mean BLEU: {report.mean_bleu:.3f}")
    print(f"  Mean Faithfulness: {report.mean_faithfulness:.3f}")
