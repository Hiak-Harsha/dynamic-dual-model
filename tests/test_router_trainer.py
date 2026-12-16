"""
tests/test_router_trainer.py — Unit & evaluation tests for continuous router training.
"""

from __future__ import annotations
import os
import tempfile

from base import ConversationState
from router import route
from router_trainer import DEFAULT_MODEL_PATH, TrainedRouterModel, cross_validate_continuous, train_continuous
from scripts.train_router import build_training_corpus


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


def test_trained_router_model_honest_cross_validation():
    assert os.path.exists(DEFAULT_MODEL_PATH), "trained_router_model.json must exist"
    corpus = build_training_corpus()
    cv = cross_validate_continuous(corpus, k_folds=5, max_epochs=250)
    assert cv["cv_accuracy"] >= 0.80
    assert cv["cv_false_muscle_rate"] <= 0.05
