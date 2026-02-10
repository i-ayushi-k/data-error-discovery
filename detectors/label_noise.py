import numpy as np
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def detect_label_issues(X, y):
    """
    Returns indices ranked from most suspicious to least suspicious
    based on low predicted probability of assigned label.
    """

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000)
    )

    probs = cross_val_predict(
        model,
        X,
        y,
        cv=5,
        method="predict_proba"
    )

    label_probs = probs[np.arange(len(y)), y]

    ranked_indices = np.argsort(label_probs)  # low confidence first

    return ranked_indices
