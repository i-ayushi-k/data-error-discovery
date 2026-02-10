# Data Error Discovery System

A harm-aware data debugging framework for detecting and mitigating noisy training samples in supervised learning.

## Features

- Synthetic label noise injection
- Label error detection using model confidence
- Representation-space anomaly detection (Isolation Forest)
- Multi-signal fusion scoring
- Influence-based harmful sample estimation
- Robust reweighting for improved generalization

## Experimental Results (Digits Dataset, 20% label noise)

- Baseline Accuracy: 89.07%
- Label Noise Detection Recall: 90.44%
- Fusion Recall: 50.20%
- Accuracy After Influence Reweighting: 92.04%

## Key Insight

Instead of deleting suspicious samples, the system uses influence-based reweighting to reduce the impact of harmful training points, improving generalization under label noise.

## Tech Stack

- Python
- Scikit-learn
- NumPy
- Isolation Forest
- Influence approximation via gradient alignment

## Usage

```bash
# clone repo
git clone https://github.com/i-ayushi-k/data-error-discovery.git
cd data-error-discovery

# create virtual environment
python -m venv venv
source venv/bin/activate    # Linux / WSL
pip install -r requirements.txt

# run evaluation
python -m experiments.evaluate_label_noise
