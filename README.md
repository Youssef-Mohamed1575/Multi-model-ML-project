# Multi-model ML Project

An end-to-end machine learning project that builds, tunes and compares classic scikit-learn models on three kinds of data, then serves all of them through one interactive GUI.

| Part | Task | Data | Models |
|---|---|---|---|
| A | Regression: predict a FIFA 21 player's market value (EUR) | FIFA 21 player dataset (18,979 players) | Linear Regression, KNN Regression |
| B | Image classification: 5 scene classes | Intel Image Classification (Kaggle) | Logistic Regression, KNN, K-Means, Voting and Stacking ensembles |
| C | Text classification: 7 Arabic news categories | SANAD, Khaleej subset (45,500 articles) | Logistic Regression, LinearSVC |
| D | GUI for live predictions and model analytics | Saved models from A, B and C | Streamlit app (`app.py`) |

Every part follows the same workflow: data loading and EDA, cleaning, a held-out test set, preprocessing, hyperparameter tuning on training or validation data only, and a final evaluation on the untouched test set.

---

## Project details
The brief: solve three machine learning problems end to end (regression on numerical data, classification on images, classification on text). For each problem the team prepares the data, trains two models, tunes them, evaluates them on unseen data, and explains which model works better and why. The trained models are then connected to a simple GUI.

### Learning objectives

1. Explore and clean a real dataset (missing values, scaling, encoding).
2. Turn images and text into numerical features a model can use.
3. Split data correctly into training, validation and test sets.
4. Tune hyperparameters using the validation set only.
5. Choose the right evaluation metrics for regression and for classification.
6. Compare models and justify conclusions with evidence.
7. Save a trained model and use it to make predictions on new inputs.

### Tasks

| Part | Requirement | Models required | Test metrics required |
|---|---|---|---|
| A: Numerical (regression) | Predict a continuous value. Short EDA (summary statistics, histograms, correlations), handle missing values, encode categorical columns, scale features, tune at least one hyperparameter | Linear Regression, KNN Regressor | MAE, RMSE, R², Predicted vs Actual plot for each model |
| B: Images (classification) | 3 to 5 classes. Resize to one fixed size, normalise pixels, extract features (raw pixels, HOG, colour histograms or PCA), tune at least one hyperparameter per model. Also apply K-Means, map each cluster to its most frequent true label, and report the Silhouette score | Logistic Regression, KNN Classifier, K-Means | Accuracy, confusion matrix, per-class precision, recall and F1 |
| C: Text (classification) | Clean text (lowercase, remove punctuation, numbers, stopwords and HTML), extract Bag of Words or TF-IDF features (state the vocabulary size), tune at least one hyperparameter per model | Logistic Regression, Linear SVM | Accuracy, confusion matrix, per-class precision, recall and F1 |
| D: GUI (mandatory) | The user enters numbers, uploads an image or types text and gets a prediction. Saved models are loaded; nothing is retrained inside the GUI | - | - |

**Bonus work included in this project:**
- **Ensembles (Part B):** soft Voting and Stacking of Logistic Regression + KNN, compared with the base models on the same test set.
- **Arabic text (Part C):** the SANAD Arabic news dataset with Arabic-specific preprocessing (diacritics removal, letter normalisation, Arabic stopwords).

### Technical rules followed

- **Data splitting:** every dataset is split into training, validation and test sets, or uses cross-validation on the training data. Classification splits are stratified so each class keeps its proportion.
- **Test set used once:** all hyperparameters are chosen on the validation set (or cross-validation), and the test set is only used for the final evaluation. Scalers, vectorizers and PCA are fitted on the training data only.
- **Reproducibility:** `random_state` is fixed in every split and model.
- **Raw data:** each dataset is used as released by its source, and all cleaning and preprocessing is done in the notebooks.

### Datasets at a glance

| Part | Dataset | Source | Samples | Classes / target | Split (train / val / test) |
|---|---|---|---|---|---|
| A | FIFA 21 raw data v2 | Included in `data/` | 18,979 rows, 77 columns (18,731 used) | Target: player market value in EUR | 14,984 / 5-fold CV / 3,747 |
| B | Intel Image Classification | [Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) | 14,077 labelled images in the 5 chosen classes (14,026 after cleaning) | buildings 2,622, forest 2,734, mountain 3,017, sea 2,778, street 2,875 | 9,537 / 1,683 / 2,806 |
| C | SANAD, Khaleej subset | Included in `data/Khaleej/` | 45,500 articles (45,485 after removing duplicates) | Culture, Finance, Medical, Politics, Religion, Sports, Tech (6,500 each) | 31,839 / 6,823 / 6,823 |

**Feature sizes:**
- **Part B:** images are 150×150 originally and are resized to 64×64. HOG + HSV colour histogram gives 1,812 features, and PCA (95% variance) reduces them to 512.
- **Part C:** TF-IDF on unigrams and bigrams, with a vocabulary of 20,000 features.

---

## Repository structure

```text
Multi-model-ML-project/
├── app.py                                  # Part D: Streamlit GUI
├── README.md
├── requirements.txt
├── data/
│   ├── fifa21 raw data v2.csv              # Part A dataset
│   ├── Khaleej/                            # Part C dataset: 7 folders x 6,500 .txt articles
│   │   ├── Culture/  Finance/  Medical/  Politics/
│   │   └── Religion/ Sports/   Tech/
│   └── Image_Dataset.md                    # Part B: link to the image data
├── Regression model/
│   ├── ML_Project_Regression (1).ipynb     # Part A notebook
│   └── models/                             # saved regression models + analytics
├── Image model/
│   ├── 01_data_preparation.ipynb           # Part B: loading, EDA, cleaning, split, features
│   ├── 02_models.ipynb                     # Part B: Logistic Regression + KNN
│   ├── 03_kmeans.ipynb                     # Part B: K-Means + cluster-to-label mapping
│   ├── 04_ensemble.ipynb                   # Part B: Voting and Stacking (bonus)
│   ├── features.py                         # shared image preprocessing (used by notebooks + GUI)
│   ├── requirements.txt
│   ├── README.md                           # Part B details
│   ├── models/                             # saved scaler, PCA and image models
│   ├── outputs/                            # split_*.csv and features.npz
│   └── Example/                            # sample images to try in the GUI
└── Text model/
    ├── Text Data Classification.ipynb      # Part C notebook
    └── models/                             # saved TF-IDF vectorizer, models + analytics
```

---

## Requirements

- Python 3.11 or newer (scikit-learn 1.9.1 needs 3.11+; the notebooks were run on Python 3.13)
- The saved models were created with **scikit-learn 1.9.1**. Use the same version so the `.joblib` files load without errors or warnings.

Create a virtual environment and install the packages:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Getting the data

GitHub does not accept files over 100 MB, so the image dataset is not in this repository. The other two datasets are included.

| Part | Dataset | In the repo? | How to get it |
|---|---|---|---|
| A | `fifa21 raw data v2.csv` | Yes, in `data/` | Nothing to do |
| C | SANAD Khaleej articles | Yes, in `data/Khaleej/` | Nothing to do |
| B | Intel Image Classification (`archive.zip`, about 350 MB) | **No** | Download from Kaggle: <https://www.kaggle.com/datasets/puneet6060/intel-image-classification> |

For Part B, download `archive.zip` from Kaggle and place it, **without unzipping it**, in the repository root (next to `app.py`). Notebook `01_data_preparation.ipynb` reads it from `../archive.zip` and extracts the 5 classes it needs by itself. A copy of the image data is also linked in [`data/Image_Dataset.md`](data/Image_Dataset.md).

```text
Multi-model-ML-project/
├── archive.zip      <- put the Kaggle download here
├── app.py
└── Image model/
```

---

## How to run

Open the repository folder in VS Code (with the Python and Jupyter extensions) and pick the `.venv` kernel in each notebook, or start Jupyter from the repository root with `jupyter notebook`. All paths in the notebooks are relative to the notebook's own folder, so no path needs editing.

### Part A: Regression

Open `Regression model/ML_Project_Regression (1).ipynb` and run all cells.

It reads `../data/fifa21 raw data v2.csv` and saves the models to `Regression model/models/` (about 1 minute). The trained models are already there, so you only need to re-run it to retrain.

### Part B: Images

Run the notebooks in `Image model/` **in this order**, because each one uses the files written by the one before:

| Order | Notebook | What it writes |
|---|---|---|
| 1 | `01_data_preparation.ipynb` | `data/` (extracted images), `outputs/split_*.csv`, `outputs/features.npz`, `models/scaler.joblib`, `models/pca.joblib` |
| 2 | `02_models.ipynb` | `models/logreg_pipeline.joblib`, `models/knn_pipeline.joblib` |
| 3 | `03_kmeans.ipynb` | `models/kmeans_model.joblib` |
| 4 | `04_ensemble.ipynb` | `models/ensemble_voting_pipeline.joblib`, `models/ensemble_stacking_pipeline.joblib` |

Notebook 01 takes a few minutes and 02 about 10 minutes (the KNN grid search). The trained image models, `outputs/features.npz` and the split files are already included, so the GUI works without re-running; you need `archive.zip` only to re-run notebook 01. See [`Image model/README.md`](Image%20model/README.md) for more detail.

### Part C: Text

Open `Text model/Text Data Classification.ipynb` and run all cells.

It reads `../data/Khaleej`, writes `data/khaleej_deduped.csv` and saves the models to `Text model/models/`. It is the slowest notebook (about 15 to 25 minutes). The trained models are already there.

---

## Part D: Launching the GUI

From the repository root:

```bash
streamlit run app.py
```

Streamlit opens the app in your browser (by default at <http://localhost:8501>). The home screen has three buttons:

- **Image**: upload a JPG or PNG photo and choose a model (Stacking, Voting, Logistic Regression, KNN or K-Means) to get the predicted scene class. Try the `.jpg` pictures in `Image model/Example/`.
- **Text**: paste an Arabic news article and get the predicted category from Logistic Regression and LinearSVC.
- **Numerical**: enter a player's attributes, choose Linear Regression (log target) or KNN (k = 3), and get a predicted market value.

Each view also has a **Model Analytics** button that shows the test results and confusion matrices or plots for that part.

> Note: the image tab loads `Image model/models/` and `Image model/outputs/features.npz`. Both are included; re-running the Part B notebooks recreates them.

---

## Results

All numbers below come from the outputs saved in the notebooks.

### Part A: Regression (FIFA 21 player value)

18,731 players after removing 248 with a value of €0. 80/20 train/test split stratified by overall rating (14,984 train / 3,747 test). Models were compared with 5-fold cross-validation on the training set.

| Model | CV mean MAE (€) | CV mean RMSE (€) | CV mean R² |
|---|---|---|---|
| Linear Regression | 2,539,104 | 5,580,283 | 0.475 |
| **Linear Regression (log target)** | **610,747** | **2,490,626** | **0.892** |
| KNN, k = 3 (raw target) | 974,235 | 3,292,918 | 0.820 |
| KNN, k = 3 (log target) | 973,767 | 3,433,642 | 0.804 |
| KNN, k = 15 (raw target) | 915,478 | 3,626,543 | 0.782 |
| KNN, k = 15 (log target) | 1,019,645 | 4,186,712 | 0.709 |

Test set results:

| Model | Test MAE (€) | Test RMSE (€) | Test R² |
|---|---|---|---|
| Linear Regression | 2,499,862 | 5,083,430 | 0.523 |
| **Linear Regression (log target)** | **582,802** | **1,894,390** | **0.934** |
| KNN, k = 3 (raw target) | 1,000,661 | 3,796,033 | 0.734 |

Predicting `log(Value)` instead of the raw value made Linear Regression much better and removed negative predictions. For KNN the best k was 3 on the raw target. The final model is **Linear Regression with a log-transformed target**, which beats KNN on every test metric.

### Part B: Image classification (Intel, 5 classes)

Classes: buildings, forest, mountain, sea, street (glacier was dropped because it looks too much like mountain). The labelled train and test images were pooled, duplicates removed, and re-split into stratified train / validation / test sets. Features: images resized to 64×64, HOG + HSV colour histogram, StandardScaler, PCA keeping 95% of the variance.

Test set: 2,806 images.

| Model | Chosen hyperparameters | Accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | C = 0.001 | 0.789 | 0.789 |
| KNN | k = 27, first 10 PCA components | 0.747 | 0.747 |
| K-Means (clusters mapped to labels) | 5 clusters, 512 PCA components | 0.516 | 0.454 |
| Voting (LR + KNN, soft) | - | 0.795 | 0.795 |
| **Stacking (LR + KNN)** | final estimator: Logistic Regression | **0.799** | **0.800** |

K-Means silhouette score on the test set is 0.029. Two clusters both map to forest, so no cluster maps to street (street recall is 0). The most common confusions for the supervised models are mountain vs sea, then buildings vs street.

### Part C: Arabic news classification (SANAD, Khaleej)

45,500 articles, 15 exact duplicates removed (45,485 left). Stratified 70 / 15 / 15 split: 31,839 train, 6,823 validation, 6,823 test. Text cleaning (HTML, diacritics, letter normalisation, digits, punctuation, stopwords), then TF-IDF with unigrams and bigrams (20,000 features). `C` was tuned on the validation set using macro F1.

| Model | Best C | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| Logistic Regression | 10.0 | 0.9801 | 0.9804 | 0.9804 |
| **LinearSVC** | 0.5 | 0.9805 | **0.9820** | **0.9820** |

Sports is the easiest category (F1 0.997 with LinearSVC). Most errors are between Religion and Culture, between Finance and Tech, and Tech articles predicted as Medical.

---

## Saved models

| Part | Folder | Files |
|---|---|---|
| A | `Regression model/models/` | `lin_reg_log.joblib`, `knn_k3.joblib`, `reg_feature_cols.joblib`, `reg_analytics.joblib`, `reg_test_comparison.png` |
| B | `Image model/models/` (included, recreated by the notebooks) | `scaler.joblib`, `pca.joblib`, `logreg_pipeline.joblib`, `knn_pipeline.joblib`, `kmeans_model.joblib`, `ensemble_voting_pipeline.joblib`, `ensemble_stacking_pipeline.joblib` |
| C | `Text model/models/` | `tfidf_vectorizer.joblib`, `logreg_model.joblib`, `linear_svc_model.joblib`, `text_analytics.joblib`, `text_confusion_matrices.png` |
