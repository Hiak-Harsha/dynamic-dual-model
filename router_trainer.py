"""
router_trainer.py — Continuous, Zero-Dependency ML Router Trainer & Calibrator.

Trains a calibrated word + character-ngram TF-IDF Logistic Regression classifier
for Muscle vs Full Brain routing with:
  - Asymmetric safety weighting (penalizes False-Muscle errors heavily)
  - Stratified train/validation evaluation & early stopping on best safety+accuracy
  - Automatic decision-threshold calibration to drive False-Muscle Rate to 0.0%
  - Continuous incremental retraining (`continuous_train`) until target accuracy
    or convergence patience is reached.
"""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
import json
import math
import os
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9_']+")
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained_router_model.json")


def extract_features(text: str) -> List[str]:
    """Extracts normalized unigrams, bigrams, and structural meta-features."""
    clean = text.strip().lower()
    tokens = _TOKEN_RE.findall(clean)
    feats: List[str] = []
    for tok in tokens:
        feats.append(f"w:{tok}")
        # Subword character n-grams improve generalization on unseen vocabulary
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                feats.append(f"c3:{tok[j:j+3]}")
    for i in range(len(tokens) - 1):
        feats.append(f"b:{tokens[i]}_{tokens[i + 1]}")
    if tokens:
        feats.append(f"start1:{tokens[0]}")
    if len(tokens) >= 2:
        feats.append(f"start2:{tokens[0]}_{tokens[1]}")

    # Structural / length signals
    n_tok = len(tokens)
    feats.append(f"len_bucket:{min(n_tok // 3, 6)}")
    if "?" in clean:
        feats.append("has_qmark")
    if any(ch.isdigit() for ch in clean):
        feats.append("has_digit")
    if any(ext in clean for ext in (".py", ".json", ".txt", ".csv", ".md", ".yaml", ".yml", ".log", ".sql")):
        feats.append("has_file_ext")
    return feats


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 30.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -30.0))
    return ez / (1.0 + ez)


@dataclass
class TrainingMetrics:
    epochs_run: int
    train_accuracy: float
    val_accuracy: float
    val_false_muscle_rate: float
    val_false_muscle_count: int
    calibrated_threshold: float
    converged: bool


class TrainedRouterModel:
    """Lightweight calibrated binary classifier: P(muscle_memory | prompt)."""

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        idf: Optional[List[float]] = None,
        weights: Optional[List[float]] = None,
        bias: float = 0.0,
        threshold: float = 0.75,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.vocab: Dict[str, int] = vocab or {}
        self.idf: List[float] = idf or []
        self.weights: List[float] = weights or []
        self.bias: float = bias
        self.threshold: float = threshold
        self.metadata: Dict[str, Any] = metadata or {}

    def _vectorize(self, text: str) -> Dict[int, float]:
        feats = extract_features(text)
        counts = Counter(f for f in feats if f in self.vocab)
        if not counts:
            return {}
        vec: Dict[int, float] = {}
        norm_sq = 0.0
        for feat, tf in counts.items():
            idx = self.vocab[feat]
            val = (1.0 + math.log(tf)) * self.idf[idx]
            vec[idx] = val
            norm_sq += val * val
        if norm_sq > 0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for idx in vec:
                vec[idx] *= inv_norm
        return vec

    def predict_proba(self, text: str) -> float:
        """Returns P(muscle_memory | text) in [0.0, 1.0]."""
        if not self.weights:
            return 0.0
        vec = self._vectorize(text)
        z = self.bias
        for idx, val in vec.items():
            z += self.weights[idx] * val
        return _sigmoid(z)

    def predict(self, text: str) -> Tuple[str, float]:
        """Returns ('muscle' | 'full_brain', probability_of_muscle)."""
        p_muscle = self.predict_proba(text)
        if p_muscle >= self.threshold:
            return "muscle", p_muscle
        return "full_brain", p_muscle

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        payload = {
            "version": "1.0",
            "bias": self.bias,
            "threshold": self.threshold,
            "vocab": self.vocab,
            "idf": self.idf,
            "weights": self.weights,
            "metadata": self.metadata,
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str = DEFAULT_MODEL_PATH) -> Optional["TrainedRouterModel"]:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            vocab=data["vocab"],
            idf=data["idf"],
            weights=data["weights"],
            bias=float(data["bias"]),
            threshold=float(data["threshold"]),
            metadata=data.get("metadata", {}),
        )


def _evaluate_split(
    model: TrainedRouterModel,
    samples: List[Tuple[str, int]],
    threshold: float,
) -> Tuple[float, float, int]:
    """Returns (accuracy, false_muscle_rate, false_muscle_count)."""
    if not samples:
        return 1.0, 0.0, 0
    correct = 0
    false_muscle = 0
    actual_brain = 0
    for text, label in samples:
        p = model.predict_proba(text)
        pred = 1 if p >= threshold else 0
        if pred == label:
            correct += 1
        if label == 0:
            actual_brain += 1
            if pred == 1:
                false_muscle += 1
    acc = correct / len(samples)
    fm_rate = (false_muscle / actual_brain) if actual_brain else 0.0
    return acc, fm_rate, false_muscle


def train_continuous(
    dataset: Iterable[Tuple[str, str]],
    max_epochs: int = 250,
    target_accuracy: float = 0.99,
    max_false_muscle_rate: float = 0.0,
    patience: int = 25,
    lr: float = 0.35,
    l2_reg: float = 1e-4,
    false_muscle_weight: float = 2.5,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[TrainedRouterModel, TrainingMetrics]:
    """Continuously trains & calibrates a router model until target accuracy or convergence.

    Labels: 'muscle' / 'muscle_memory' -> 1, everything else -> 0 ('full_brain').
    """
    rng = random.Random(seed)
    normalized: List[Tuple[str, int]] = []
    for text, label in dataset:
        y = 1 if str(label).lower() in {"muscle", "muscle_memory", "1", "true"} else 0
        normalized.append((text.strip(), y))

    if not normalized:
        raise ValueError("Cannot train router model on an empty dataset.")

    # Stratified split
    pos = [s for s in normalized if s[1] == 1]
    neg = [s for s in normalized if s[1] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    val_pos_n = max(1, int(len(pos) * val_fraction)) if len(pos) > 2 else 0
    val_neg_n = max(1, int(len(neg) * val_fraction)) if len(neg) > 2 else 0
    val_set = pos[:val_pos_n] + neg[:val_neg_n]
    train_set = pos[val_pos_n:] + neg[val_neg_n:]
    if not val_set:
        val_set = list(normalized)

    # Build vocabulary & IDF from training set (or full if tiny)
    df: Counter = Counter()
    for text, _ in train_set:
        for feat in set(extract_features(text)):
            df[feat] += 1

    vocab = {feat: idx for idx, feat in enumerate(sorted(df.keys()))}
    n_docs = len(train_set)
    idf = [math.log((n_docs + 1.0) / (df[feat] + 1.0)) + 1.0 for feat in sorted(df.keys())]
    weights = [0.0] * len(vocab)
    bias = 0.0

    model = TrainedRouterModel(vocab=vocab, idf=idf, weights=weights, bias=bias, threshold=0.75)

    # Pre-vectorize training set for fast epoch iterations
    train_vecs = [(model._vectorize(t), y) for t, y in train_set]

    best_score = -1.0
    best_state = (list(weights), bias, 0.75)
    no_improve = 0
    epochs_run = 0
    converged = False

    for epoch in range(1, max_epochs + 1):
        epochs_run = epoch
        step_lr = lr / (1.0 + 0.02 * epoch)
        rng.shuffle(train_vecs)

        for vec, y in train_vecs:
            z = bias
            for idx, val in vec.items():
                z += weights[idx] * val
            p = _sigmoid(z)

            # Asymmetric gradient weight: false-muscle (y=0, high p) penalized heavily
            sample_w = false_muscle_weight if y == 0 else 1.0
            err = (p - y) * sample_w

            bias -= step_lr * err
            for idx, val in vec.items():
                grad = err * val + l2_reg * weights[idx]
                weights[idx] -= step_lr * grad

        model.weights = weights
        model.bias = bias

        # Calibrate threshold on validation set for <= max_false_muscle_rate and max accuracy
        best_ep_acc = -1.0
        best_ep_tau = 0.75
        best_ep_fm = 1.0
        for step_i in range(25, 99, 2):
            tau = step_i / 100.0
            acc, fm_rate, _ = _evaluate_split(model, val_set, tau)
            if fm_rate <= max_false_muscle_rate and acc > best_ep_acc:
                best_ep_acc = acc
                best_ep_tau = tau
                best_ep_fm = fm_rate

        if best_ep_acc < 0:
            # Fallback if no threshold hits max_false_muscle_rate yet: minimize fm_rate first
            candidates = []
            for step_i in range(25, 99, 2):
                tau = step_i / 100.0
                acc, fm_rate, _ = _evaluate_split(model, val_set, tau)
                candidates.append((fm_rate, -acc, tau, acc))
            candidates.sort()
            best_ep_fm, _, best_ep_tau, best_ep_acc = candidates[0]

        composite = best_ep_acc - (5.0 * best_ep_fm)
        if composite > best_score + 1e-6:
            best_score = composite
            best_state = (list(weights), bias, best_ep_tau)
            no_improve = 0
        else:
            no_improve += 1

        if best_ep_fm <= max_false_muscle_rate and best_ep_acc >= target_accuracy:
            converged = True
            break
        if no_improve >= patience:
            converged = True
            break

    model.weights, model.bias, model.threshold = best_state
    train_acc, _, _ = _evaluate_split(model, train_set, model.threshold)
    val_acc, val_fm_rate, val_fm_count = _evaluate_split(model, val_set, model.threshold)
    model.metadata = {
        "epochs_run": epochs_run,
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "val_false_muscle_rate": round(val_fm_rate, 4),
        "val_false_muscle_count": val_fm_count,
        "threshold": model.threshold,
        "num_samples": len(normalized),
        "vocab_size": len(vocab),
    }

    metrics = TrainingMetrics(
        epochs_run=epochs_run,
        train_accuracy=train_acc,
        val_accuracy=val_acc,
        val_false_muscle_rate=val_fm_rate,
        val_false_muscle_count=val_fm_count,
        calibrated_threshold=model.threshold,
        converged=converged,
    )
    return model, metrics


def cross_validate_continuous(
    dataset: Iterable[Tuple[str, str]],
    k_folds: int = 5,
    max_epochs: int = 250,
    target_accuracy: float = 0.99,
    max_false_muscle_rate: float = 0.0,
    patience: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified K-fold cross-validation with zero data leakage.

    Each fold trains from scratch on (K-1) folds and evaluates on the unseen K-th fold.
    """
    rng = random.Random(seed)
    normalized: List[Tuple[str, str]] = [(t.strip(), lbl) for t, lbl in dataset]
    pos = [s for s in normalized if str(s[1]).lower() in {"muscle", "muscle_memory", "1", "true"}]
    neg = [s for s in normalized if s not in pos]
    rng.shuffle(pos)
    rng.shuffle(neg)

    folds: List[List[Tuple[str, str]]] = [[] for _ in range(k_folds)]
    for i, item in enumerate(pos):
        folds[i % k_folds].append(item)
    for i, item in enumerate(neg):
        folds[i % k_folds].append(item)

    total_test = 0
    total_correct = 0
    total_false_muscle = 0
    total_false_brain = 0
    total_actual_brain = 0
    fold_results: List[Dict[str, Any]] = []

    for fold_idx in range(k_folds):
        test_fold = folds[fold_idx]
        train_folds = [item for j, f in enumerate(folds) if j != fold_idx for item in f]

        model, _ = train_continuous(
            train_folds,
            max_epochs=max_epochs,
            target_accuracy=target_accuracy,
            max_false_muscle_rate=max_false_muscle_rate,
            patience=patience,
            seed=seed + fold_idx,
        )

        test_bin = [
            (t, 1 if str(l).lower() in {"muscle", "muscle_memory", "1", "true"} else 0)
            for t, l in test_fold
        ]
        acc, fm_rate, fm_count = _evaluate_split(model, test_bin, model.threshold)
        actual_brain = sum(1 for _, y in test_bin if y == 0)
        correct = int(round(acc * len(test_bin)))
        fb_count = len(test_bin) - correct - fm_count

        total_test += len(test_bin)
        total_correct += correct
        total_false_muscle += fm_count
        total_false_brain += fb_count
        total_actual_brain += actual_brain
        fold_results.append({
            "fold": fold_idx + 1,
            "n": len(test_bin),
            "accuracy": round(acc, 4),
            "false_muscle": fm_count,
            "false_brain": fb_count,
            "threshold": model.threshold,
        })

    return {
        "k_folds": k_folds,
        "total_samples": total_test,
        "cv_accuracy": round(total_correct / max(1, total_test), 4),
        "cv_false_muscle_count": total_false_muscle,
        "cv_false_muscle_rate": round(total_false_muscle / max(1, total_actual_brain), 4),
        "cv_false_brain_count": total_false_brain,
        "folds": fold_results,
    }


_CACHED_ROUTER_MODEL: Optional[TrainedRouterModel] = None
_CACHED_ROUTER_MTIME: Optional[float] = None


def get_cached_router_model(path: str = DEFAULT_MODEL_PATH) -> Optional[TrainedRouterModel]:
    """Loads and caches the trained router model in memory, auto-reloading if updated on disk."""
    global _CACHED_ROUTER_MODEL, _CACHED_ROUTER_MTIME
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    if _CACHED_ROUTER_MODEL is None or _CACHED_ROUTER_MTIME != mtime:
        _CACHED_ROUTER_MODEL = TrainedRouterModel.load(path)
        _CACHED_ROUTER_MTIME = mtime
    return _CACHED_ROUTER_MODEL
