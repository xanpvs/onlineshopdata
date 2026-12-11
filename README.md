# Online Shoppers Purchasing Intention – Streamlit Classification App

**Student:** Mahmut Berat Ergün
**Student number:** 0515240055

**Live app:** LINK_WILL_BE_ADDED_AFTER_DEPLOYMENT

---

## Project Description

This Streamlit web application predicts whether an online shopping session will end with a
purchase. It uses the browsing behaviour of a visitor (pages visited, time spent on pages,
Google Analytics metrics, visit date and visitor information) and a Random Forest classifier.

The application has six tabs:

1. **Data Overview** – dataset description, preview, data types, `describe()`, missing values and class distribution
2. **Data Visualization** – histogram, box plot and scatter plot with comments
3. **Data Pre-processing** – correlation analysis and one-hot encoding
4. **Feature Importance & Selection** – Random Forest feature importance
5. **Classification Model** – accuracy and error rate on the test set
6. **Make a Prediction** – interactive form to predict a new session

## Aim of the Problem

Most visits to an online store do not turn into sales (only about 15% of the sessions in this
dataset end with a purchase). Recognising sessions with a high purchase probability helps
companies target offers, discounts or live support to the right visitors and use their marketing
budget more efficiently.

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset
- **Source:** UCI Machine Learning Repository – https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
- **Size:** 12,330 rows (sessions), 18 columns
- **Each row:** one user session; the sessions were collected over one year, each belonging to a different user
- **Target variable:** `Revenue` (True = purchase, False = no purchase); 84.5% False, 15.5% True
- **Predictive variables (17):**
  - Numerical (10): Administrative, Administrative_Duration, Informational, Informational_Duration,
    ProductRelated, ProductRelated_Duration, BounceRates, ExitRates, PageValues, SpecialDay
  - Categorical (7): Month, VisitorType, Weekend, OperatingSystems, Browser, Region, TrafficType
    (the last four are stored as integers but are category codes)
- **Missing values:** none
- **Duplicates:** 125 identical rows, removed before the train/test split (12,205 rows remain)

## Pre-processing Techniques

1. **Correlation Analysis** – Pearson correlation heatmap of the numerical variables (training set).
   The strongest relationship is between BounceRates and ExitRates (r ≈ 0.90). No variable was removed.
2. **Categorical Encoding** – One-hot encoding of the 7 categorical variables (17 → 74 columns).

Standardization was evaluated but not applied, because Random Forest is not sensitive to feature scales.

**Data leakage prevention:** the encoder and the model are placed in one scikit-learn `Pipeline`
(`ColumnTransformer` + `RandomForestClassifier`) and fitted **only on the training set**. The test set
and the user inputs only pass through the fitted pipeline.

## Feature Importance Method

**Random Forest Feature Importance** (impurity-based), calculated from the model trained on the
training set. The importance of the one-hot columns is summed for each original variable.
PageValues is by far the most important variable, followed by ExitRates, ProductRelated_Duration
and ProductRelated. SpecialDay, VisitorType and Weekend are the least important.

## Classification Model

- **Algorithm:** `RandomForestClassifier(n_estimators=200, random_state=42)`
- **Train/test split:** 80% / 20%, `random_state=42`, `stratify=y`

## Model Results (test set)

| Metric | Value |
|---|---|
| Accuracy | 90.17% |
| Error rate (1 − accuracy) | 9.83% |
| Baseline (always predicting "False") | 84.35% |

Because the classes are imbalanced, the accuracy is compared with the baseline: the model improves
the accuracy by 5.82 percentage points.

## Run Locally

```bash
# 1. Create and activate a virtual environment (Python 3.12)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install the requirements
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```

## Project Structure

```
├── app.py              # Streamlit application
├── requirements.txt    # Python libraries
├── data/dataset.csv    # Online Shoppers Purchasing Intention Dataset
└── README.md
```

## References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online
   shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.
   *Neural Computing and Applications*, 31(10), 6893–6908. https://doi.org/10.1007/s00521-018-3523-0
2. Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning
   Repository. https://doi.org/10.24432/C5F88Q
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning
   Research*, 12, 2825–2830.
4. Streamlit documentation – https://docs.streamlit.io
5. Plotly Express documentation – https://plotly.com/python/plotly-express/

## AI Use Statement

I used **Claude (Anthropic)** as an AI assistant during this project for:

- suggesting and comparing candidate datasets for the topic,
- simplifying and making the Streamlit application code more readable,
- drafting the explanations shown in the app and this README,

How I checked the outputs:

- I ran the exploration script on my own computer and compared the results (row count, missing
  values, duplicates, class distribution) with the information on the UCI dataset page.
- I ran the application locally and checked that all six tabs work, that the accuracy and error rate
  are calculated from the test set, and that the prediction form gives results.
- I reviewed the code to make sure the pre-processing is inside the Pipeline and fitted only on the
  training set (no data leakage).
- I checked that the chart comments match the values shown in the app.

All final decisions (dataset choice, removing duplicates, keeping PageValues, choosing Random Forest)
were made and approved by me.
