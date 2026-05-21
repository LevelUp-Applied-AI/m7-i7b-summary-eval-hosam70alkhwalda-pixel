"""
qa_utils.py — QA utility functions for the Summarize-then-QA stretch.
Ported from Lab 7B lab.py.
"""

import os
import re
import string
from collections import Counter

from transformers import pipeline


# ── Model name helper ────────────────────────────────────────────────────────

def get_qa_model_name() -> str:
    """Return the QA model name, allowing CI override via environment variable."""
    return os.environ.get(
        "QA_MODEL_FOR_CI", "distilbert-base-cased-distilled-squad"
    )


# ── Pipeline builder ─────────────────────────────────────────────────────────

def build_qa_pipeline(model_name: str):
    """Build and return a Hugging Face question-answering pipeline."""
    return pipeline("question-answering", model=model_name)


# ── Answer normalization ─────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    """
    Lowercase, remove punctuation, articles, and extra whitespace.
    Mirrors the SQuAD official evaluation script.
    """
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


# ── Metrics ──────────────────────────────────────────────────────────────────

def exact_match(prediction: str, ground_truth: str) -> int:
    """Return 1 if normalized prediction equals normalized ground truth, else 0."""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def token_f1(prediction: str, ground_truth: str) -> float:
    """
    Compute token-level F1 between prediction and ground truth.
    Mirrors the SQuAD official evaluation script.
    """
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


# ── Single prediction ────────────────────────────────────────────────────────

def predict_one(qa, question: str, context: str) -> dict:
    """
    Run the QA pipeline on a single (question, context) pair.

    Returns the raw pipeline output dict:
        {"score": float, "start": int, "end": int, "answer": str}
    """
    result = qa(question=question, context=context)
    return result