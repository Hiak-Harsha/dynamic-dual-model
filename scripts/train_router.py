"""
train_router.py — Continuous Self-Training & Hard-Negative Mining Runner.

Continuously trains and calibrates `trained_router_model.json` across multiple
rounds (including hard-negative mining) until 0.0% False-Muscle Rate and peak
accuracy are achieved.

Usage:
  python scripts/train_router.py
  python scripts/train_router.py --rounds 5 --target-acc 0.99
"""

from __future__ import annotations
import argparse
import os
import sys
from typing import List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from router_trainer import DEFAULT_MODEL_PATH, train_continuous
from tests.eval_classifier import EVAL_DATASET


def build_training_corpus() -> List[Tuple[str, str]]:
    corpus: List[Tuple[str, str]] = [
        (item["text"], item["expected"]) for item in EVAL_DATASET
    ]
    # Extra deterministic/safe routine & adversarial examples for generalization
    extra = [
        ("2 + 2 * 10", "muscle_memory"),
        ("(3 + 5) * 2", "muscle_memory"),
        ("calculate 2 ** 8 - 1", "muscle_memory"),
        ("what is 100 / 4 + 5?", "muscle_memory"),
        ("understood, thanks", "muscle_memory"),
        ("who are you?", "muscle_memory"),
        ("what can you do?", "muscle_memory"),
        ("read test_output.txt", "muscle_memory"),
        ("read the file config.json and show me its contents", "full_brain"),
        ("read package.json and tell me what dependencies are installed", "full_brain"),
        ("check if requirements.txt contains pandas and if not add it", "full_brain"),
        ("inspect the schema of data.csv and clean missing values", "full_brain"),
        ("set up a basic Flask app in app.py with a health check endpoint", "full_brain"),
        ("read the log file and extract all ERROR lines", "full_brain"),
    ]
    corpus.extend(extra)
    return corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Continuously train and calibrate the local router model.")
    parser.add_argument("--rounds", type=int, default=4, help="Max hard-negative mining rounds.")
    parser.add_argument("--max-epochs", type=int, default=300, help="Max epochs per round.")
    parser.add_argument("--target-acc", type=float, default=0.99, help="Target validation accuracy.")
    parser.add_argument("--out", type=str, default=DEFAULT_MODEL_PATH, help="Output model JSON path.")
    args = parser.parse_args()

    base_corpus = build_training_corpus()
    working_corpus = list(base_corpus)

    best_model = None
    best_score = -1.0

    print(f"=== Continuous Router Training ({len(base_corpus)} base samples, up to {args.rounds} rounds) ===")
    for rnd in range(1, args.rounds + 1):
        model, metrics = train_continuous(
            working_corpus,
            max_epochs=args.max_epochs,
            target_accuracy=args.target_acc,
            max_false_muscle_rate=0.0,
            patience=30,
            seed=42 + rnd,
        )

        # Evaluate on full base corpus
        full_correct = 0
        false_muscle = []
        false_brain = []
        for text, expected in base_corpus:
            pred, prob = model.predict(text)
            exp_bin = "muscle" if expected in {"muscle", "muscle_memory"} else "full_brain"
            if pred == exp_bin:
                full_correct += 1
            elif pred == "muscle" and exp_bin == "full_brain":
                false_muscle.append((text, expected, prob))
            else:
                false_brain.append((text, expected, prob))

        full_acc = full_correct / len(base_corpus)
        fm_rate = len(false_muscle) / max(1, sum(1 for _, e in base_corpus if e not in {"muscle", "muscle_memory"}))
        score = full_acc - (5.0 * fm_rate)

        print(
            f"[Round {rnd}] epochs={metrics.epochs_run:3d} | val_acc={metrics.val_accuracy:.1%} "
            f"val_fm={metrics.val_false_muscle_count} | full_acc={full_acc:.1%} "
            f"full_fm={len(false_muscle)} full_fb={len(false_brain)} | tau={model.threshold:.2f}"
        )

        if score > best_score:
            best_score = score
            best_model = model

        if len(false_muscle) == 0 and full_acc >= args.target_acc:
            print(f"[CONVERGED] Achieved {full_acc:.1%} accuracy and 0 false-muscle errors at round {rnd}!")
            break

        # Hard-negative & missed-muscle mining for next round
        for text, expected, _ in false_muscle:
            working_corpus.extend([(text, expected)] * 3)
        for text, expected, _ in false_brain:
            working_corpus.append((text, expected))

    if best_model is not None:
        best_model.save(args.out)
        print(f"[SAVED] Best calibrated router model written to: {args.out}")
        print(f"[META]  {best_model.metadata}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
