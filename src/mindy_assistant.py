from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


MINDY_EXAMPLES = {
    "nsl_kdd": [
        "how do I test NSL KDD", "run the nsl-kdd dataset", "evaluate intrusion detection data",
        "test the bundled network security csv", "how can I run the attack dataset",
        "show me the NSL KDD testing steps", "evaluate normal and attack traffic",
    ],
    "model": [
        "can this app train an AI model", "create an intrusion detection model",
        "train a model from NSL KDD", "download the trained model", "build me a classifier",
        "save the AI model as a file", "what model does this app create",
    ],
    "report": [
        "can it give me a report", "download the evaluation report", "export report and predictions",
        "show the model metrics report", "where can I get the confusion matrix",
        "save the results as markdown", "give me classification metrics",
    ],
    "results": [
        "explain my latest test results", "what is the accuracy", "how did the model perform",
        "tell me the latest F1 and recall", "what does the report say",
        "summarize the current evaluation", "show the latest model score",
    ],
    "features": [
        "what can this app do", "show me the app features", "how do I use ModelMind",
        "help me get started", "how do I upload a model", "what tools are available",
        "can I audit python code", "how can I compare models",
    ],
    "identity": [
        "who are you", "what is MINDY", "tell me about yourself", "are you an AI chatbot",
        "what does MINDY mean", "are you the ModelMind assistant", "hello MINDY",
    ],
}


@lru_cache(maxsize=1)
def _intent_model():
    questions = []
    intents = []
    for intent, examples in MINDY_EXAMPLES.items():
        questions.extend(examples)
        intents.extend([intent] * len(examples))
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    )
    return model.fit(questions, intents)


def _current_results(result: dict | None) -> str:
    if not result:
        return "Run **NSL-KDD Lab → Train and evaluate** first, then ask me to explain the holdout scores."
    attack_recall = result.get("attack_recall")
    attack_line = f" Attack recall is **{attack_recall:.1%}**." if attack_recall is not None else ""
    return (
        f"Your latest **{result['target_mode']}** holdout has **{result['accuracy']:.1%} accuracy**, "
        f"**{result['f1_macro']:.1%} macro F1**, **{result['precision_macro']:.1%} macro precision**, "
        f"and **{result['recall_macro']:.1%} macro recall** across {result['test_rows']:,} test rows."
        f"{attack_line} Download the report and test predictions from NSL-KDD Lab."
    )


def answer_mindy(question: str, latest_result: dict | None = None) -> dict:
    query = question.strip()
    if not query:
        return {"reply": "Ask me about ModelMind, NSL-KDD testing, trained models, or reports.", "intent": "help", "confidence": 1.0}

    model = _intent_model()
    probabilities = model.predict_proba([query])[0]
    best = int(probabilities.argmax())
    intent = str(model.classes_[best])
    confidence = float(probabilities[best])
    low = query.lower()

    if any(term in low for term in ("nsl-kdd", "nsl kdd", "intrusion", "network attack", "attack traffic")):
        intent = "nsl_kdd"
    elif any(term in low for term in ("report", "confusion matrix", "classification metrics", "export results")):
        intent = "report"
    elif any(term in low for term in ("accuracy", "macro f1", "latest result", "latest score", "how did the model perform")):
        intent = "results"

    responses = {
        "nsl_kdd": (
            "Open **NSL-KDD Lab**, keep **Bundled NSL-KDD dataset** selected, choose binary detection or attack-family labels, "
            "set the training row limit, and click **Train and evaluate**. The app uses a stratified holdout and shows the metrics, confusion matrix, and leading features."
        ),
        "model": (
            "Yes. **NSL-KDD Lab** trains a scikit-learn Random Forest intrusion detector. After evaluation, use **Download trained model (.joblib)** "
            "to save the fitted pipeline with its feature and label metadata."
        ),
        "report": (
            "Yes. After an NSL-KDD run, download a Markdown report with holdout metrics, per-class scores, confusion matrix, and leading features. "
            "You can also download row-level test predictions as CSV and the fitted model as a `.joblib` file."
        ),
        "results": _current_results(latest_result),
        "features": (
            "ModelMind can evaluate models and prediction CSVs, inspect uploaded files, audit Python and notebooks, review chatbot Q&A, "
            "train and test an NSL-KDD intrusion detector, export reports, and explain app results."
        ),
        "identity": (
            "I’m **MINDY**, ModelMind’s in-app assistant. I use a small local intent model and the app’s current evaluation context "
            "to guide you through ModelMind and NSL-KDD. I’m scoped to this app and don’t call an external LLM API."
        ),
    }
    if confidence < 0.2 and intent not in ("nsl_kdd", "report", "results"):
        intent = "scope"
    reply = responses.get(
        intent,
        "I can help with ModelMind features, NSL-KDD evaluation, reports, trained models, and the latest test results. Which one would you like to know about?",
    )
    return {"reply": reply, "intent": intent, "confidence": confidence}
