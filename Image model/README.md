# Part B - Image classification (Intel Image Classification, 5 classes)

Classes: buildings, forest, mountain, sea, street (glacier dropped, it looks too much like mountain).

## How to run

1. Install: `pip install -r requirements.txt`
2. Put the original Kaggle `archive.zip` one folder above this one (`../archive.zip`), or change `DATA_ZIP` in notebook 01.
   Dataset link: https://www.kaggle.com/datasets/puneet6060/intel-image-classification
3. Run `01_data_preparation.ipynb` (about 1-2 minutes). It extracts the images to `data/`, cleans and splits them,
   extracts features and writes `outputs/` and `models/scaler.joblib`, `models/pca.joblib`.
4. Run `02_models.ipynb` (about 1-2 minutes). It tunes and evaluates Logistic Regression and KNN and writes
   `models/logreg_pipeline.joblib` and `models/knn_pipeline.joblib`.
5. Run `03_kmeans.ipynb` (K-Means, cluster-to-label mapping, Silhouette). Writes `models/kmeans_model.joblib`.
6. Run `04_ensemble.ipynb` (bonus: Voting and Stacking of LR + KNN). Writes `models/ensemble_voting_pipeline.joblib`
   and `models/ensemble_stacking_pipeline.joblib`. Needs 01 and 02 to have been run first.

## Files

| File | What it is |
|---|---|
| `features.py` | Shared preprocessing and feature extraction (resize 64x64, scale 0-1, HOG + HSV histogram). Imported by both notebooks, the K-Means notebook and the GUI. |
| `01_data_preparation.ipynb` | Loading, EDA, cleaning, stratified split, preprocessing, features, StandardScaler + PCA. |
| `02_models.ipynb` | Logistic Regression (tune C), KNN (tune k and number of PCA components), test metrics, comparison, saving models. |
| `03_kmeans.ipynb` | K-Means (5 clusters), number of PCA components tuned on validation, cluster-to-label mapping, test metrics, Silhouette score. |
| `04_ensemble.ipynb` | Bonus: soft Voting and Stacking of Logistic Regression + KNN, compared with the base models on the same test set. |
| `outputs/split_*.csv` | The exact train / validation / test images (path + label). |
| `outputs/features.npz` | Scaled + PCA features and labels per split. Load this for K-Means so every model uses the same data. |
| `models/*.joblib` | Fitted scaler, PCA and the two final pipelines for the GUI. |

## For the K-Means notebook

```python
import numpy as np
d = np.load("outputs/features.npz")
X_train, y_train = d["X_train_p"], d["y_train"]
X_test, y_test = d["X_test_p"], d["y_test"]
```

## For the GUI (Part D)

```python
import joblib
import features as F                      
model = joblib.load("models/logreg_pipeline.joblib")   
x = F.features_from_file(uploaded_file)   
label = model.predict(x)[0]
confidence = model.predict_proba(x).max()
```

## Results on the test set (2,806 images)

| Model | Chosen hyperparameters | Accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | C = 0.001 | 0.789 | 0.789 |
| KNN | k = 27, first 10 PCA components | 0.747 | 0.747 |
| K-Means (mapped) | 5 clusters, all 512 PCA components | 0.516 | 0.454 |
| Voting (LR + KNN, soft) | - | 0.795 | 0.795 |
| Stacking (LR + KNN) | final estimator: Logistic Regression | 0.799 | 0.800 |

K-Means Silhouette score (test): 0.029. Two clusters both map to forest, so no cluster maps to street (street recall 0).

Main confusions: mountain vs sea, then buildings vs street.
