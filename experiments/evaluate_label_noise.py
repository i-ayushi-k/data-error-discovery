import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from detectors.label_noise import detect_label_issues
from detectors.outliers import detect_outliers
from detectors.influence import compute_influence_scores


def main():

    # ---------------------------------
    # Load Dataset
    # ---------------------------------
    digits = load_digits()
    X = digits.data
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # ---------------------------------
    # Inject Synthetic Noise
    # ---------------------------------
    np.random.seed(42)

    noise_fraction = 0.2
    n_samples = len(y_train)
    n_noisy = int(noise_fraction * n_samples)

    noisy_indices = np.random.choice(n_samples, n_noisy, replace=False)

    y_train_noisy = y_train.copy()

    for idx in noisy_indices:
        current_label = y_train_noisy[idx]
        new_label = np.random.choice(
            [l for l in np.unique(y) if l != current_label]
        )
        y_train_noisy[idx] = new_label

    print("Training on noisy data...")

    # ---------------------------------
    # Baseline Model
    # ---------------------------------
    baseline_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000)
    )

    baseline_model.fit(X_train, y_train_noisy)
    baseline_preds = baseline_model.predict(X_test)

    baseline_acc = accuracy_score(y_test, baseline_preds)

    print(f"Baseline Accuracy (Noisy Data): {baseline_acc:.4f}")
    print(f"\nTrue noisy samples injected: {n_noisy}")

    # ---------------------------------
    # Label Noise Detection
    # ---------------------------------
    print("\nRunning label noise detection...")
    label_rank = detect_label_issues(X_train, y_train_noisy)

    label_recall = len(
        set(label_rank[:n_noisy]) & set(noisy_indices)
    ) / n_noisy

    print(f"Label Detection Recall: {label_recall:.4f}")

    # ---------------------------------
    # Outlier Detection
    # ---------------------------------
    print("\nRunning representation-space outlier detection...")
    outlier_rank, outlier_scores = detect_outliers(
        X_train,
        contamination=0.2
    )

    outlier_recall = len(
        set(outlier_rank[:n_noisy]) & set(noisy_indices)
    ) / n_noisy

    print(f"Outlier Detection Recall: {outlier_recall:.4f}")

    # ---------------------------------
    # Fusion of Signals
    # ---------------------------------
    print("\nCombining detection signals...")

    combined_score = np.zeros(len(X_train))

    for rank, idx in enumerate(label_rank):
        combined_score[idx] += (len(X_train) - rank)

    for rank, idx in enumerate(outlier_rank):
        combined_score[idx] += (len(X_train) - rank)

    fusion_rank = np.argsort(-combined_score)

    fusion_recall = len(
        set(fusion_rank[:n_noisy]) & set(noisy_indices)
    ) / n_noisy

    print(f"Fusion Detection Recall: {fusion_recall:.4f}")

    # ---------------------------------
    # Influence-Based Detection
    # ---------------------------------
    print("\nRunning influence-based detection...")

    influence_rank, influence_scores = compute_influence_scores(
        X_train, y_train_noisy,
        X_test, y_test
    )

    influence_recall = len(
        set(influence_rank[:n_noisy]) & set(noisy_indices)
    ) / n_noisy

    print(f"Influence Detection Recall: {influence_recall:.4f}")

    # ---------------------------------
    # Reweight Using Influence
    # ---------------------------------
    print("\nRetraining with influence-based reweighting...")

    influence_norm = influence_scores - np.min(influence_scores)
    influence_norm = influence_norm / np.max(influence_norm)

    # Harmful → lower weight
    sample_weights = 1.0 - influence_norm
    sample_weights = np.clip(sample_weights, 0.2, 1.0)

    clean_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=5000)
    )

    clean_model.fit(
        X_train,
        y_train_noisy,
        logisticregression__sample_weight=sample_weights
    )

    clean_preds = clean_model.predict(X_test)
    clean_acc = accuracy_score(y_test, clean_preds)

    print(f"Accuracy After Influence Reweighting: {clean_acc:.4f}")


if __name__ == "__main__":
    main()
