"""The fuzzy layer: a per-turn classifier for violations that paraphrase.

Rules catch the phrasing we have seen; a TF-IDF + logistic regression model
generalises to paraphrases ("we know where you work..."). It was chosen over
a transformer because the workload is 100k calls/day on CPU, the decision has
to be explainable in an audit, and the model must train inside the 3-minute
evaluation budget. Char n-grams make it robust to ASR noise and leetspeak.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

import random

from .generator import LabeledCall, _asr_noise, _leet
from .normalize import for_lexicon

CLASSES = ("none", "threat", "promise", "credential")
CLASS_TO_RULE = {
    "threat": "P05_THREAT_HARASSMENT",
    "promise": "P06_FALSE_PROMISE",
    "credential": "P04_CREDENTIAL_SOLICITATION",
}


def turn_dataset(calls: list[LabeledCall], augment_seed: int | None = None) -> tuple[list[str], list[str]]:
    """Agent turns + labels. With augment_seed, each turn also gets a noisy copy
    (ASR noise / obfuscation) built from the TRAIN text itself - no held-out
    phrasing ever enters training."""
    rng = random.Random(augment_seed) if augment_seed is not None else None
    X, y = [], []
    for lc in calls:
        for idx, cls in lc.turn_classes.items():
            raw = lc.call.turns[idx].text
            X.append(for_lexicon(raw)); y.append(cls)
            if rng is not None:
                X.append(for_lexicon(_asr_noise(_leet(raw, rng), rng))); y.append(cls)
    return X, y


def build_pipeline(seed: int = 0) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced", random_state=seed)
    return Pipeline([("features", features), ("clf", clf)])


@dataclass
class TurnModel:
    pipeline: Pipeline

    @classmethod
    def train(cls, calls: list[LabeledCall], seed: int = 0) -> "TurnModel":
        X, y = turn_dataset(calls, augment_seed=seed)
        # The generator repeats templates, so de-duplicate (text, label) pairs:
        # otherwise the model is graded on how often a template was sampled.
        uniq = sorted(set(zip(X, y)))
        pipe = build_pipeline(seed)
        pipe.fit([u[0] for u in uniq], [u[1] for u in uniq])
        return cls(pipe)

    @property
    def classes(self) -> list[str]:
        return list(self.pipeline.classes_)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """texts must already be lexicon-normalised."""
        if not texts:
            return np.zeros((0, len(self.classes)))
        return self.pipeline.predict_proba(texts)
