# Classifier Comparison and Cost-Sensitive Decisions

This project turns the supplied Colab notebook into a reproducible, self-contained classification study. It compares five classifiers, evaluates forward and backward feature selection, and demonstrates how a pre-declared false-negative cost can change a probability decision threshold.

## What changed from the supplied notebook

- Replaced private Google Drive CSV paths with scikit-learn's bundled Wisconsin Diagnostic Breast Cancer dataset.
- Kept the earlier source notebook as `source/KiaRocky_Classifiers_original.ipynb` and the newly supplied Minimum Distance notebook as `source/MinMaxDis_original.ipynb` for reference.
- Removed repeated plotting blocks, obsolete scikit-learn plotting functions, and a copied feature-vector section that depended on unavailable `nat.csv` and `inter.csv` files.
- Corrected the cost-sensitive example so feature selection and model fitting use training data only. The held-out labels are used only for final evaluation; they are never used to fit a threshold or calibrator.
- Made the positive class explicit: malignant = 1, benign = 0.

## Experiments

The program creates a stratified 75/25 train/test split (seed 42). On the training partition, it performs five-fold ROC-AUC cross-validation and fits five classifiers on all features and on the selected subsets:

- Gaussian Naive Bayes
- Logistic Regression
- RBF Support Vector Machine
- 5-nearest neighbors
- Random Forest

Forward and backward sequential selection each choose eight features using a scaled K-nearest-neighbor estimator and three-fold cross-validation. Both selectors are fit only on the training partition. The report includes accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, average precision, and cross-validation ROC-AUC mean and standard deviation.

The final example uses a Random Forest and compares the default 0.5 threshold with an illustrative cost threshold. The costs are set before evaluation (false positive = 1, false negative = 5), giving a threshold of 1/6 under the usual expected-cost rule. This is an educational example on a public benchmark, not a medical recommendation; a real system would require probability calibration, domain-specific costs, external validation, and expert oversight.

## Run

```bash
python -m pip install -r requirements.txt
python classifier_benchmark.py
```

To choose another output directory:

```bash
python classifier_benchmark.py --output-dir results
```

The run writes:

- `results/metrics.json` — complete experiment configuration and metrics
- `results/classifier_metrics.csv` — one row per model and feature set
- `results/selected_features.csv` — feature names for the full, forward, and backward sets
- `results/classifier_comparison.png` — ROC-AUC and cost comparison chart

The executed notebook is `classifiers.ipynb`. It contains the complete workflow and can be opened in Google Colab after this repository is published.

## Data

The bundled scikit-learn dataset has 569 records and 30 numeric measurements. No private data or separate download is required. Any reported score is for one fixed holdout split; it should not be read as a guarantee of performance on new data.


## Minimum Distance Classifier experiment

The supplied `MinMaxDis.ipynb` uses a nearest-class-centroid (Minimum Distance Classifier) model on Iris, Digits, Wine, and Breast Cancer. The original notebook is preserved at `source/MinMaxDis_original.ipynb`; the executable, self-contained notebook is `minimum_distance_classifier.ipynb`. The implementation makes the repeated splits deterministic and fits MinMax scaling separately on each training split before calculating class centroids. It evaluates 100 stratified 80/20 splits per dataset.

Run locally:

```bash
python minimum_distance_classifier.py --resamplings 100
```

Results are written under `results/minimum_distance/`: `metrics.json`, per-split scores, dataset summaries, the accuracy distribution plot, and a train-fitted PCA decision-region illustration for Iris. Mean test accuracy (standard deviation across repeated splits) was: Iris 0.922 (0.050), Digits 0.902 (0.014), Wine 0.956 (0.027), and Breast Cancer 0.939 (0.023). Because the repeated holdouts overlap, these standard deviations measure split sensitivity and are not confidence intervals. The model is a baseline whose Euclidean centroid assumption may not suit every dataset.

Open the self-contained notebook in [Google Colab](https://colab.research.google.com/github/kiarocky/Classifiers/blob/main/minimum_distance_classifier.ipynb).
