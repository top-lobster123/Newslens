# 📰 NewsLens – News Article Classifier

NewsLens classifies news text into 8 categories (Business, Education, Entertainment, Health, Politics,
Science, Sports, Technology) and shows the model's confidence. Built as a college mini project with a
Streamlit web app.

## Project pipeline
1. **Data collection** – `data/news_classification_dataset.csv` (30,000 rows, 8 categories; see `data/data_dictionary.csv`).
2. **Preprocessing & features** – English stop-word removal, TF-IDF with unigrams + bigrams (max 20,000 features).
3. **Model training** – Multinomial Naive Bayes and Logistic Regression compared; the better one is saved as a
   scikit-learn `Pipeline` (TF-IDF + classifier) in `models/news_classifier.joblib`. Full workflow: `notebooks/news_classification.ipynb`.
4. **Evaluation** – accuracy, precision, recall, F1, classification report and confusion matrix in `reports/`.
5. **Deployment** – `app.py` (Streamlit) loads the saved model; no training happens in the app.

## Results (from `reports/`)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Multinomial Naive Bayes | 1.0 | 1.0 | 1.0 | 1.0 |
| Logistic Regression (selected) | 1.0 | 1.0 | 1.0 | 1.0 |

### ⚠️ Limitations (please read)
- The dataset has 30,000 rows but only **16 distinct texts** (template-style data), and every test text also
  appears in the training set. The perfect scores therefore reflect **memorisation**, not real-world accuracy.
- The TF-IDF vocabulary has only 198 terms, so ordinary news text often gets low-confidence predictions.
  The app warns when confidence is below 50%.
- Future work: retrain on a larger real-world news dataset (the app needs no changes).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
`scikit-learn` is pinned to 1.9.1, the version the model was trained with.

## Folder structure
```
app.py                Streamlit app
models/               news_classifier.joblib, model_info.json
reports/              model_comparison.csv, classification_report.txt, confusion_matrix.png, ...
notebooks/            news_classification.ipynb
data/                 dataset + data dictionary
predict.py            small helper for command-line predictions
requirements.txt
```

## Deployment
Deployed with Streamlit Community Cloud (main file: `app.py`). Live URL: _add after deployment_.

## Team
_Add team member names and roles._
