# ML Leakage Pipeline Assignment

This repository contains a complete solution for evaluating classification models while demonstrating and fixing data leakage.

## Repository Name

Recommended submission repository name:

**ml-leakage-pipeline-yourname**

## Problem Summary

You are asked to:

1. Reproduce a flawed workflow that introduces data leakage.
2. Fix the workflow using a Scikit-learn Pipeline and cross-validation.
3. Compare Decision Tree performance at multiple depths and identify the best bias-variance tradeoff.

## Dataset

Synthetic binary classification dataset generated with:

```python
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
```

## File Structure

- `ml_leakage_pipeline.py`: Main assignment script (all three tasks).

## Task 1: Flawed Baseline (Leakage)

### What was done

- Applied `StandardScaler` to the **entire** dataset first.
- Performed `train_test_split` after scaling.
- Trained `LogisticRegression`.
- Evaluated train and test accuracy.

### Why this is wrong

This leaks information because scaling parameters (mean/std) were learned from the full dataset, including the test set. Test distribution statistics should never influence training-time transformations.

### Results

- Train Accuracy: **0.8738**
- Test Accuracy: **0.8250**

## Task 2: Correct Workflow with Pipeline + 5-Fold CV

### What was done

- Split raw data first using `train_test_split`.
- Built a pipeline:
  - `StandardScaler`
  - `LogisticRegression`
- Ran 5-fold cross-validation on the training split only using `cross_val_score`.

### Results

- Mean CV Accuracy: **0.8700**
- CV Standard Deviation: **0.0150**

## Task 3: Decision Tree Depth Experiment

Using the same train-test split from Task 2, trained `DecisionTreeClassifier` with depths `1`, `5`, and `20`.

| max_depth | Train Accuracy | Test Accuracy |
|-----------|----------------|---------------|
| 1         | 0.8788         | 0.8550        |
| 5         | 0.9563         | 0.8950        |
| 20        | 1.0000         | 0.8650        |

### Interpretation

- `max_depth=1` underfits.
- `max_depth=20` overfits (perfect train accuracy, weaker test performance).
- `max_depth=5` gives the best test accuracy and the best balance between fit and generalization.

## How to Run

From the project root:

```powershell
c:/python313/python.exe ml_leakage_pipeline.py
```

## Dependencies

- Python 3.x
- scikit-learn
- numpy

Install if needed:

```powershell
pip install numpy scikit-learn
```

## Submission Checklist

- [x] Implemented all three tasks in a single `.py` file.
- [x] Included leakage explanation.
- [x] Included pipeline + cross-validation metrics.
- [x] Included depth comparison table and interpretation.
- [ ] Push to public GitHub repository.
- [ ] Submit repository link on the course portal.
