"""Handwritten digit recognizer: compare classical models, evaluate on a held-out test set,
and save the model plus figures.

Data: scikit-learn's bundled digits set (1,797 images, 8x8 pixels, values 0-16).

Usage:  python train.py [--seed 42] [--test_size 0.25]
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)


def candidates(seed):
    return {
        "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "random_forest": make_pipeline(RandomForestClassifier(n_estimators=300, random_state=seed)),
        "svm_rbf": make_pipeline(StandardScaler(), SVC()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_size", type=float, default=0.25)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    d = load_digits()
    X, y = d.data, d.target
    X_tr, X_te, y_tr, y_te, img_tr, img_te = train_test_split(
        X, y, d.images, test_size=a.test_size, stratify=y, random_state=a.seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=a.seed)

    cv_scores = {}
    for name, m in candidates(a.seed).items():
        s = cross_val_score(m, X_tr, y_tr, cv=cv)
        cv_scores[name] = {"mean_acc": round(float(s.mean()), 4), "std": round(float(s.std()), 4)}
        print(f"{name:20s} CV accuracy = {s.mean():.4f} +/- {s.std():.4f}")
    best = max(cv_scores, key=lambda k: cv_scores[k]["mean_acc"])

    grid = {"svc__C": [1, 5, 10, 30], "svc__gamma": ["scale", 0.003, 0.01]} if best == "svm_rbf" else {}
    search = GridSearchCV(candidates(a.seed)[best], grid or {"standardscaler__with_mean": [True]},
                          cv=cv).fit(X_tr, y_tr)
    model = search.best_estimator_
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    print(f"\nBest: {best} {search.best_params_}  CV={search.best_score_:.4f}")
    print(f"Test accuracy = {acc:.4f}  ({int((pred != y_te).sum())} errors / {len(y_te)})")

    fig, ax = plt.subplots(figsize=(6, 5.5))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion matrix, {best} (test accuracy {acc:.3f})")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=130); plt.close()

    wrong = np.where(pred != y_te)[0][:12]
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.2))
    for axi in axes.ravel():
        axi.axis("off")
    for axi, i in zip(axes.ravel(), wrong):
        axi.imshow(img_te[i], cmap="gray_r")
        axi.set_title(f"true {y_te[i]} / pred {pred[i]}", fontsize=9)
    fig.suptitle("Misclassified test images (8x8 pixels)")
    plt.tight_layout(); plt.savefig(out / "misclassified.png", dpi=130); plt.close()

    (out / "metrics.json").write_text(json.dumps({
        "seed": a.seed, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "cv_accuracy": cv_scores, "best_model": best,
        "test_accuracy": round(float(acc), 4), "test_errors": int((pred != y_te).sum())}, indent=2))
    joblib.dump(model, "model.joblib")
    print("Saved results/ and model.joblib")


if __name__ == "__main__":
    main()
