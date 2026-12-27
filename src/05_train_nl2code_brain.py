"""
Train & Evaluate the ModelMind NL2Code AI Brain (Natural Language -> Python Code).
Saves `outputs/models/nl2code_brain.pkl` and reports hold-out accuracy & macro F1.
"""

from pathlib import Path
from nl2code_engine import BRAIN_PATH, train_nl2code_brain


def main():
    bundle = train_nl2code_brain(BRAIN_PATH)
    print(f"Trained NL2Code AI Brain -> {BRAIN_PATH}")
    print(f"Training intents : {len(bundle['intents'])} ({', '.join(bundle['intents'])})")
    print(f"Labeled samples  : {bundle['n_samples']}")
    print(f"Hold-out Accuracy: {bundle['holdout_accuracy']:.1%}")
    print(f"Hold-out Macro F1: {bundle['holdout_f1_macro']:.3f}")


if __name__ == "__main__":
    main()
