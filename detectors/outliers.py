import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_outliers(X, contamination=0.2):
    """
    Returns:
        ranked_indices (most anomalous first)
        scores
    """

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        contamination=contamination,
        random_state=42
    )

    iso.fit(X_scaled)

    scores = iso.decision_function(X_scaled)

    ranked_indices = np.argsort(scores)  # lower score = more anomalous

    return ranked_indices, scores
