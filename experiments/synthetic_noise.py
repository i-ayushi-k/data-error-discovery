import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def inject_label_noise(y, noise_rate=0.2, num_classes=10):
    y_noisy = y.copy()
    n_noisy = int(len(y) * noise_rate)

    noisy_idx = np.random.choice(len(y), n_noisy, replace=False)

    for idx in noisy_idx:
        original = y[idx]
        # Harder noise: flip to neighboring digit
        new_label = (original + np.random.choice([-1, 1])) % num_classes
        y_noisy[idx] = new_label

    return y_noisy, noisy_idx


def load_noisy_data(noise_rate=0.2):
    X, y = load_digits(return_X_y=True)

    y_noisy, noisy_idx = inject_label_noise(y, noise_rate=noise_rate)

    return train_test_split(
        X, y_noisy, test_size=0.2, random_state=42
    ), noisy_idx
