"""
tests/test_router_trainer.py — Unit & evaluation tests for continuous router training.
"""

from __future__ import annotations
import os
import tempfile

from base import ConversationState
from router import route
from router_trainer import DEFAULT_MODEL_PATH, TrainedRouterModel, train_continuous
from tests.eval_classifier import EVAL_DATASET


def test_continuous_training_converges_and_roundtrips():
    samples = [
        ("hi", "muscle_memory"),
        ("hello there", "muscle_memory"),
        ("thanks", "muscle_memory"),
        ("what is the capital of France?", "muscle_memory"),
        ("write a python script to parse csv", "full_brain"),
        ("debug the failing unit test in auth.py", "full_brain"),
        ("delete all rows from users table", "full_brain"),
        ("check today's stock price", "full_brain"),
    ]
    model, metrics = train_continuous(samples, max_epochs=100, target_accuracy=0.95)
    assert metrics.epochs_run >= 1
    assert metrics.val_false_muscle_count == 0

    tmp_path = tempfile.mktemp(suffix="_router_model.json")
    try:
        model.save(tmp_path)
        loaded = TrainedRouterModel.load(tmp_path)
        assert loaded is not None
        assert loaded.threshold == model.threshold
        p_hi, _ = loaded.predict("hi")
        assert p_hi == "muscle"
        p_brain, _ = loaded.predict("debug the failing unit test in auth.py")
        assert p_brain == "full_brain"
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_trained_router_model_zero_false_muscle_on_eval_dataset():
    assert os.path.exists(DEFAULT_MODEL_PATH), "trained_router_model.json must exist"
    correct = 0
    false_muscle = 0
    for item in EVAL_DATASET:
        decision = route(item["text"], ConversationState(), cache=None, memory=None, provider=None)
        pred = "muscle_memory" if decision.pathway == "muscle" else "full_brain"
        if pred == item["expected"]:
            correct += 1
        elif pred == "muscle_memory" and item["expected"] == "full_brain":
            false_muscle += 1

    assert false_muscle == 0
    assert correct / len(EVAL_DATASET) >= 0.98
