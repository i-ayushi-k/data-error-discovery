import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def compute_influence_scores(X_train, y_train, X_val, y_val):
    """
    Approximate influence using gradient alignment
    between training samples and validation loss.
    """

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model = LogisticRegression(max_iter=5000)
    model.fit(X_train_scaled, y_train)

    # Predicted probabilities
    train_probs = model.predict_proba(X_train_scaled)
    val_probs = model.predict_proba(X_val_scaled)

    # One-hot encode labels
    n_classes = train_probs.shape[1]
    y_train_onehot = np.eye(n_classes)[y_train]
    y_val_onehot = np.eye(n_classes)[y_val]

    # Compute gradients
    train_gradients = (train_probs - y_train_onehot)[:, :, None] * X_train_scaled[:, None, :]
    train_gradients = train_gradients.reshape(len(X_train), -1)

    val_gradient = (val_probs - y_val_onehot)[:, :, None] * X_val_scaled[:, None, :]
    val_gradient = val_gradient.reshape(len(X_val), -1).mean(axis=0)

    # Influence score = negative dot product
    influence_scores = -train_gradients.dot(val_gradient)

    # Higher score = more harmful
    ranked_indices = np.argsort(-influence_scores)

    return ranked_indices, influence_scores
