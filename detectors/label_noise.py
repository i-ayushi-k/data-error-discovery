import numpy as np
from cleanlab.filter import find_label_issues
from sklearn.linear_model import LogisticRegression

def detect_label_issues(X, y):
    model = LogisticRegression(max_iter=2000)
    model.fit(X, y)

    probs = model.predict_proba(X)

    issues = find_label_issues(
        labels=y,
        pred_probs=probs,
        return_indices_ranked_by="self_confidence"
    )

    return issues
