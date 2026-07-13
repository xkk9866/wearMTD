"""
Subject-identity leakage probe.

Question we want to answer for the paper:

    *Given a model trained for affect classification, how easy is it to
    decode subject identity from its penultimate (content) representation?*

Lower decoding accuracy ⇒ less subject-identity information leaked into
``h_c`` ⇒ better content/style disentanglement.

The probe is the standard linear readout used in domain-adaptation papers
(Ganin et al. 2016, Akuzawa et al. 2020): freeze the model, extract
``h_c`` for every window in the training set, fit a logistic regression /
shallow MLP to predict the subject id on a stratified 70/30 split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.utils.data import DataLoader


@dataclass
class LeakageResult:
    classifier: str
    n: int
    n_subjects: int
    chance: float
    test_acc: float
    test_balanced_acc: float
    test_macro_f1: float
    train_acc: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "classifier": self.classifier,
            "n": self.n, "n_subjects": self.n_subjects,
            "chance": self.chance,
            "test_acc": self.test_acc,
            "test_balanced_acc": self.test_balanced_acc,
            "test_macro_f1": self.test_macro_f1,
            "train_acc": self.train_acc,
            "leakage_above_chance": self.test_acc - self.chance,
        }


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    feature_fn: Optional[Callable[[nn.Module, Tensor], Tensor]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run ``model`` on ``loader`` in eval mode and return
    ``(features, subj_labels, y_labels)``.

    The default ``feature_fn`` first tries ``model.features(x)``, falling
    back to ``model(x)`` (logits).  Override with a custom callable when the
    model has a non-standard penultimate layer.
    """
    if feature_fn is None:
        def feature_fn(m, x):
            if hasattr(m, "features") and callable(m.features):
                try:
                    return m.features(x)
                except Exception:
                    pass
            return m(x)

    model.eval()
    feats, subjs, ys = [], [], []
    with torch.no_grad():
        for batch in loader:
            x, _b, y, subj = batch
            x = x.to(device)
            f = feature_fn(model, x)
            feats.append(f.detach().cpu().numpy())
            subjs.append(subj.numpy())
            ys.append(y.numpy())
    return (
        np.concatenate(feats, axis=0),
        np.concatenate(subjs, axis=0),
        np.concatenate(ys, axis=0),
    )


# ---------------------------------------------------------------------------
# Subject classification
# ---------------------------------------------------------------------------
def subject_classification_score(
    features: np.ndarray,
    subj_labels: np.ndarray,
    *,
    classifier: str = "lr",
    test_size: float = 0.3,
    seed: int = 0,
    max_iter: int = 1000,
) -> LeakageResult:
    """Fit a subject classifier on a stratified 70/30 split and return a
    summary.  The chance baseline is ``1 / n_subjects`` (uniform prior).
    """
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(subj_labels, dtype=np.int64)
    n_subj = int(np.unique(y).size)
    chance = 1.0 / max(n_subj, 1)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr); X_te = scaler.transform(X_te)
    if classifier == "lr":
        clf = LogisticRegression(max_iter=max_iter, n_jobs=-1,
                                 multi_class="multinomial",
                                 random_state=seed)
    elif classifier == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=max_iter,
                            random_state=seed)
    else:
        raise ValueError(f"unknown classifier: {classifier}")
    clf.fit(X_tr, y_tr)
    yp_tr = clf.predict(X_tr)
    yp_te = clf.predict(X_te)
    return LeakageResult(
        classifier=classifier,
        n=int(len(X)), n_subjects=n_subj,
        chance=float(chance),
        test_acc=float(accuracy_score(y_te, yp_te)),
        test_balanced_acc=float(balanced_accuracy_score(y_te, yp_te)),
        test_macro_f1=float(f1_score(y_te, yp_te, average="macro")),
        train_acc=float(accuracy_score(y_tr, yp_tr)),
    )


# ---------------------------------------------------------------------------
# End-to-end probe given a trained model and a dataset
# ---------------------------------------------------------------------------
def run_leakage_probe(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    classifier: str = "lr",
    test_size: float = 0.3,
    seed: int = 0,
    feature_fn: Optional[Callable[[nn.Module, Tensor], Tensor]] = None,
) -> Dict[str, Any]:
    feats, subjs, ys = extract_features(model, loader, device, feature_fn)
    marginal = subject_classification_score(
        feats, subjs, classifier=classifier, test_size=test_size, seed=seed,
    )

    # Class-conditional: train one subject classifier inside each affect
    # class and average the test accuracy.  This is the metric the
    # class-conditional HSIC penalty is designed to push down.
    classes = sorted(np.unique(ys).tolist())
    cc_per_class: Dict[int, Dict[str, float]] = {}
    for cls in classes:
        mask = (ys == int(cls))
        if int(mask.sum()) < 30:
            continue
        cls_feats = feats[mask]
        cls_subjs = subjs[mask]
        n_unique = int(np.unique(cls_subjs).size)
        if n_unique < 3:
            continue
        try:
            res_cls = subject_classification_score(
                cls_feats, cls_subjs,
                classifier=classifier, test_size=test_size, seed=seed,
            )
            cc_per_class[int(cls)] = res_cls.as_dict()
        except Exception as e:
            cc_per_class[int(cls)] = {"error": str(e)}

    # Aggregate class-conditional readability
    test_accs = [v.get("test_acc")
                 for v in cc_per_class.values()
                 if isinstance(v.get("test_acc"), float)]
    bal_accs = [v.get("test_balanced_acc")
                for v in cc_per_class.values()
                if isinstance(v.get("test_balanced_acc"), float)]
    mf1s = [v.get("test_macro_f1")
            for v in cc_per_class.values()
            if isinstance(v.get("test_macro_f1"), float)]
    cc_summary = {
        "cc_mean_test_acc": float(np.mean(test_accs)) if test_accs else None,
        "cc_mean_balanced_acc": float(np.mean(bal_accs)) if bal_accs else None,
        "cc_mean_macro_f1": float(np.mean(mf1s)) if mf1s else None,
        "cc_num_classes_used": len(test_accs),
        "cc_per_class": cc_per_class,
    }

    return (marginal.as_dict()
            | {"feature_dim": int(feats.shape[1])}
            | cc_summary)
