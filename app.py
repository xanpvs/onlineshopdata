import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Online Shoppers Classification",
    page_icon="🛒",
    layout="wide"
)

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
# Dosya yolu app.py'nin bulunduğu klasöre göre hesaplanır (Streamlit Cloud'da da çalışır)
DATA_PATH = Path(__file__).parent / "data" / "dataset.csv"
DATASET_URL = "https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset"

TARGET = "Revenue"
NUMERICAL_COLS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay"
]
# OperatingSystems, Browser, Region, TrafficType sayı gibi görünür ama kategori kodudur
CATEGORICAL_COLS = [
    "Month", "VisitorType", "Weekend",
    "OperatingSystems", "Browser", "Region", "TrafficType"
]
FEATURES = NUMERICAL_COLS + CATEGORICAL_COLS

DESCRIPTIONS = {
    "Administrative": "Number of administrative pages visited (account, login, etc.)",
    "Administrative_Duration": "Total time spent on administrative pages (seconds)",
    "Informational": "Number of informational pages visited (contact, about, etc.)",
    "Informational_Duration": "Total time spent on informational pages (seconds)",
    "ProductRelated": "Number of product-related pages visited",
    "ProductRelated_Duration": "Total time spent on product-related pages (seconds)",
    "BounceRates": "Share of visitors who entered on the page and left without another request (Google Analytics)",
    "ExitRates": "Share of the page's views that were the last in the session (Google Analytics)",
    "PageValues": "Average value of the pages visited before a transaction (Google Analytics)",
    "SpecialDay": "Closeness of the visit to a special day such as Valentine's Day (0-1)",
    "Month": "Month of the visit",
    "VisitorType": "New, returning or other visitor",
    "Weekend": "Whether the visit was on a weekend",
    "OperatingSystems": "Operating system of the visitor (category code)",
    "Browser": "Browser of the visitor (category code)",
    "Region": "Region of the visitor (category code)",
    "TrafficType": "Traffic source of the visit (category code)",
}

# Bütün grafiklerde aynı renkler: mavi = satın alma, gri = satın alma yok
COLORS = {"True": "#2563EB", "False": "#94A3B8"}


# ---------------------------------------------------------------------------
# Veri yükleme ve model eğitimi
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model():
    # 1) Birebir tekrar eden satırları sil (veriden bir şey öğrenmediği için split'ten önce yapılabilir)
    data = load_data().drop_duplicates()

    # 2) X / y ve stratified train-test split
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3) Pipeline: OneHotEncoder + RandomForest
    #    Encoder model ile aynı Pipeline içinde olduğu için SADECE training set'e fit edilir
    #    -> test seti ve kullanıcı girdileri aynı öğrenilmiş dönüşümden geçer (data leakage yok)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", "passthrough", NUMERICAL_COLS),
        ],
        verbose_feature_names_out=False,
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ])

    # 4) Eğitim yalnızca training set ile
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


raw_df = load_data()
df = raw_df.drop_duplicates().reset_index(drop=True)
model, X_train, X_test, y_train, y_test = train_model()

accuracy = accuracy_score(y_test, model.predict(X_test))
error_rate = 1 - accuracy
baseline = 1 - y_test.mean()  # her oturuma "False" diyen modelin accuracy'si

# Grafiklerde renk eşlemesi için target'ı metne çeviriyoruz
plot_df = df.assign(Revenue=df[TARGET].astype(str))

# ---------------------------------------------------------------------------
# Başlık
# ---------------------------------------------------------------------------
st.title("🛒 Online Shoppers Purchasing Intention")
st.write(
    "A classification app that predicts whether an online shopping session "
    f"will end with a purchase. Data source: [UCI Machine Learning Repository]({DATASET_URL})"
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Data Overview",
    "Data Visualization",
    "Data Pre-processing",
    "Feature Importance & Selection",
    "Classification Model",
    "Make a Prediction",
])

# ===========================================================================
# TAB 1 - DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("Data Overview")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
**Dataset:** Online Shoppers Purchasing Intention Dataset
(C. O. Sakar, S. Polat, M. Katircioglu, Y. Kastro, 2019)

**Source:** [UCI Machine Learning Repository]({DATASET_URL})

**Project:** Using the browsing behaviour of a visitor (pages visited, time spent,
Google Analytics metrics, visit date and visitor information), we predict whether
the session ends with a **purchase**.

**What does each row represent?** One row is one user session. The sessions were
collected over a one-year period, each belonging to a different user.
""")
    with col2:
        st.markdown("""
**Why is this important?** Most visits to an online store do not turn into sales.
Recognising sessions with a high purchase probability helps companies target offers,
discounts or live support to the right visitors and use their marketing budget efficiently.

**Target variable - `Revenue`:** Binary categorical variable.
`True` = the session ended with a purchase, `False` = no purchase.

**Predictive variables:** 17 variables (10 numerical, 7 categorical), described below.
""")

    st.subheader("Dataset Size")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{raw_df.shape[0]:,}")
    c2.metric("Columns", raw_df.shape[1])
    c3.metric("Numerical predictors", len(NUMERICAL_COLS))
    c4.metric("Categorical predictors", len(CATEGORICAL_COLS))

    st.subheader("Data Preview")
    st.dataframe(raw_df.head(10))

    st.subheader("Variables and Data Types")
    variables = pd.DataFrame({
        "Variable": FEATURES + [TARGET],
        "Type": ["Numerical"] * len(NUMERICAL_COLS) + ["Categorical"] * len(CATEGORICAL_COLS) + ["Target"],
        "Data type": [str(raw_df[c].dtype) for c in FEATURES + [TARGET]],
        "Description": [DESCRIPTIONS[c] for c in FEATURES] + ["Did the session end with a purchase?"],
    })
    st.dataframe(variables, hide_index=True)
    st.caption(
        "OperatingSystems, Browser, Region and TrafficType are stored as integers, "
        "but they are category codes, so they are treated as categorical variables."
    )

    st.subheader("Summary Statistics - describe()")
    st.dataframe(raw_df[NUMERICAL_COLS].describe().T.round(3))

    st.subheader("Missing Values and Duplicates")
    m1, m2 = st.columns(2)
    with m1:
        st.dataframe(raw_df.isnull().sum().rename("Missing Count"))
    with m2:
        st.metric("Total missing values", int(raw_df.isnull().sum().sum()))
        st.metric("Duplicate rows", len(raw_df) - len(df))
        st.write(
            "There are no missing values, so no imputation is needed. "
            "Duplicate rows are removed before the train/test split, so the same session "
            "cannot appear in both the training and the test set."
        )

    st.subheader("Target Variable Class Distribution")
    class_counts = raw_df[TARGET].value_counts().rename_axis(TARGET).reset_index(name="Count")
    class_counts["Percentage (%)"] = (class_counts["Count"] / len(raw_df) * 100).round(2)
    d1, d2 = st.columns([2, 1])
    with d1:
        fig = px.bar(
            class_counts.assign(Revenue=class_counts[TARGET].astype(str)),
            x=TARGET, y="Count", color=TARGET, color_discrete_map=COLORS,
            text="Count", title="Class Distribution of Revenue",
        )
        st.plotly_chart(fig)
    with d2:
        st.dataframe(class_counts, hide_index=True)
        st.write(
            "The classes are **imbalanced**: about 85% of the sessions end without a purchase. "
            "Therefore `stratify=y` is used in the train/test split, and the model accuracy is "
            "compared with a baseline that always predicts `False`."
        )

# ===========================================================================
# TAB 2 - DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.header("Data Visualization")
    st.write(
        "Charts use the data after removing duplicates. "
        "Blue = purchase (True), grey = no purchase (False). "
        "You can change the variables; the comments below each chart refer to the default variable."
    )

    # --- Histogram ---
    st.subheader("1. Histogram")
    hist_var = st.selectbox("Variable", NUMERICAL_COLS, index=NUMERICAL_COLS.index("PageValues"), key="hist")
    log_scale = st.checkbox("Log scale on the y-axis", value=True)
    fig = px.histogram(
        plot_df, x=hist_var, color=TARGET, color_discrete_map=COLORS,
        barmode="overlay", nbins=60, log_y=log_scale,
        title=f"Histogram of {hist_var} by Revenue",
        labels={"count": "Number of sessions"},
    )
    st.plotly_chart(fig)
    st.write(
        "**Comment (PageValues):** The histogram shows the distribution of PageValues for both classes. "
        "About 88% of the sessions without a purchase have PageValues = 0, while this share is only "
        "about 19% for sessions with a purchase. The distribution is right-skewed and concentrated at zero, "
        "and positive values belong mostly to the purchase class. This clear separation suggests that "
        "PageValues will be the strongest predictor of the target."
    )

    # --- Box plot ---
    st.subheader("2. Box Plot")
    box_var = st.selectbox("Variable", NUMERICAL_COLS, index=NUMERICAL_COLS.index("ExitRates"), key="box")
    fig = px.box(
        plot_df, x=TARGET, y=box_var, color=TARGET, color_discrete_map=COLORS,
        title=f"Box Plot of {box_var} by Revenue",
    )
    st.plotly_chart(fig)
    st.write(
        "**Comment (ExitRates):** The box plot compares the median, quartiles and outliers of ExitRates "
        "for both classes. Sessions with a purchase have a clearly lower median (≈0.016) and upper quartile "
        "(≈0.025) than sessions without a purchase (≈0.028 and ≈0.052). The boxes still overlap, so "
        "ExitRates alone cannot separate the classes, but it adds useful information for the model."
    )

    # --- Scatter plot ---
    st.subheader("3. Scatter Plot")
    s1, s2 = st.columns(2)
    x_var = s1.selectbox("X axis", NUMERICAL_COLS, index=NUMERICAL_COLS.index("BounceRates"))
    y_var = s2.selectbox("Y axis", NUMERICAL_COLS, index=NUMERICAL_COLS.index("ExitRates"))
    fig = px.scatter(
        plot_df, x=x_var, y=y_var, color=TARGET, color_discrete_map=COLORS,
        opacity=0.5, title=f"{x_var} vs {y_var}",
    )
    st.plotly_chart(fig)
    st.write(
        "**Comment (BounceRates vs ExitRates):** The two variables have a strong positive, almost linear "
        "relationship. Sessions with a purchase are concentrated in the lower-left corner where both rates "
        "are low, while the point BounceRates = ExitRates = 0.20 contains almost only sessions without a "
        "purchase (3 purchases out of 575 sessions). Because the two variables carry similar information, "
        "they are examined again in the correlation analysis."
    )

# ===========================================================================
# TAB 3 - DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.header("Data Pre-processing")
    st.write(
        f"All analyses in this tab use **only the training set** ({len(X_train):,} sessions; "
        f"test set: {len(X_test):,} sessions). Steps that learn from the data are placed in a "
        "scikit-learn **Pipeline** and fitted only on the training set to prevent **data leakage**."
    )
    st.markdown("""
- **Duplicates:** 125 identical rows were removed before the split.
- **Missing values:** checked, none found, so no imputation was needed.
- **Technique 1:** Correlation Analysis
- **Technique 2:** Categorical Encoding (One-Hot Encoding)
- **Standardization:** evaluated but not applied (explained below).
""")

    # --- Technique 1: Correlation ---
    st.subheader("Technique 1: Correlation Analysis")
    st.write(
        "**Why?** Highly correlated variables carry similar information. Knowing them helps us "
        "interpret the feature importance results. **Before:** 10 numerical variables whose "
        "relationships are unknown. **Process:** Pearson correlation matrix of the training set."
    )
    corr = X_train[NUMERICAL_COLS].corr().round(2)
    fig = px.imshow(
        corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title="Correlation Heatmap (training set)",
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig)
    st.write(
        "**After / interpretation:** The strongest relationship is between BounceRates and ExitRates "
        "(r ≈ 0.90), which matches the scatter plot. The number of pages and the time spent on them are "
        "also strongly related (e.g. ProductRelated and ProductRelated_Duration, r ≈ 0.85). "
        "No variable was removed, because no pair is identical and Random Forest can handle "
        "correlated variables. However, correlated variables may share their importance in the model."
    )

    # --- Technique 2: Encoding ---
    st.subheader("Technique 2: Categorical Encoding (One-Hot Encoding)")
    st.write(
        "**Why?** The model only accepts numbers, but Month and VisitorType contain text. "
        "OperatingSystems, Browser, Region and TrafficType are numbers, but they are only codes: "
        "Region 4 is not 'bigger' than Region 2. One-hot encoding creates a separate 0/1 column for every category."
    )
    st.write("**Before** (first 5 rows of the training set):")
    st.dataframe(X_train[CATEGORICAL_COLS].head())

    preprocessor = model.named_steps["preprocessor"]  # training set'e fit edilmiş encoder
    encoded = pd.DataFrame(
        preprocessor.transform(X_train.head()),
        columns=preprocessor.get_feature_names_out(),
    )
    st.write("**After** (same 5 rows, first 15 columns):")
    st.dataframe(encoded.iloc[:, :15])
    st.write(
        f"**Interpretation:** The 17 predictors became {encoded.shape[1]} columns. For example, Month is "
        "split into Month_Feb, Month_Mar, ... and only one of them is 1 in each row. "
        "`handle_unknown='ignore'` prevents errors if a new category appears in the prediction form."
    )

    # --- Scaling ---
    st.subheader("Normalization / Standardization")
    st.dataframe(X_train[NUMERICAL_COLS].agg(["min", "median", "max"]).T.round(3))
    st.write(
        "The scales are very different: durations reach tens of thousands of seconds while BounceRates "
        "and ExitRates are between 0 and 0.20. KNN uses distances, so it would require standardization. "
        "**Random Forest does not**: each tree compares one variable with a threshold "
        "(e.g. PageValues > 0.5), and scaling does not change the order of the values. "
        "Therefore standardization is not needed for our model and is not applied."
    )

# ===========================================================================
# TAB 4 - FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.header("Feature Importance & Selection")
    st.write(
        "**Method: Random Forest Feature Importance.** We use the same algorithm for classification, "
        "so taking the importance directly from the trained model is the most consistent choice. "
        "It works with both numerical and categorical variables. The model is trained **only on the "
        "training set**, so no information from the test set is used."
    )

    # One-hot sütunlarının önemini orijinal değişken adı altında topluyoruz (ör. Month_Feb + Month_Mar ... = Month)
    encoder = preprocessor.named_transformers_["cat"]
    original_names = []
    for col, categories in zip(CATEGORICAL_COLS, encoder.categories_):
        original_names += [col] * len(categories)
    original_names += NUMERICAL_COLS

    importance = (
        pd.Series(model.named_steps["classifier"].feature_importances_, index=original_names)
        .groupby(level=0).sum()
        .sort_values(ascending=False)
        .round(4)
        .rename_axis("Variable")
        .reset_index(name="Importance")
    )

    f1, f2 = st.columns([3, 2])
    with f1:
        fig = px.bar(
            importance.sort_values("Importance"), x="Importance", y="Variable",
            orientation="h", title="Random Forest Feature Importance (training set)",
            color_discrete_sequence=[COLORS["True"]],
        )
        fig.update_layout(height=550)
        st.plotly_chart(fig)
    with f2:
        st.dataframe(importance, hide_index=True, height=550)

    zero_pv_rate = df[df["PageValues"] == 0][TARGET].mean() * 100
    st.write(
        "**Interpretation:** PageValues is by far the most important variable (about one third of the "
        "total importance), which matches the histogram in the Data Visualization tab. ExitRates, "
        "ProductRelated_Duration and ProductRelated follow; this agrees with the box plot and with the "
        "correlation analysis, where page counts and durations were related. Month is the most important "
        "categorical variable, as the purchase rate changes by month. SpecialDay, VisitorType and Weekend "
        "are the least important variables and add little information to the model."
    )
    st.write(
        "**Is PageValues data leakage?** No. It is a Google Analytics page metric calculated from past "
        "transactions, so it is available during the session. If it revealed the target directly, sessions "
        f"with PageValues = 0 would never end with a purchase, but {zero_pv_rate:.1f}% of them do. "
        "Therefore PageValues is kept as a predictor, and all 17 variables are used in the final model."
    )

# ===========================================================================
# TAB 5 - CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.header("Classification Model")

    r1, r2, r3 = st.columns(3)
    r1.metric("Accuracy (test set)", f"{accuracy:.2%}")
    r2.metric("Error rate (1 - accuracy)", f"{error_rate:.2%}")
    r3.metric("Baseline accuracy (always 'False')", f"{baseline:.2%}")

    st.subheader("Why RandomForestClassifier?")
    st.markdown("""
- The numerical variables have **very different scales and skewed distributions**. KNN is distance-based
  and is strongly affected by this; Random Forest is not.
- Random Forest is **robust to outliers**, which are common in the duration variables.
- After one-hot encoding there are **many 0/1 columns**, which weaken KNN's distance calculation.
- Random Forest gives **feature importance** directly (Feature Importance tab).
""")

    st.subheader("Modelling Steps")
    st.markdown(f"""
1. **X** = 17 predictors, **y** = `Revenue`
2. **Train/test split:** test size = 20%, `random_state=42`, `stratify=y`
3. **Pipeline:** OneHotEncoder (categorical) + passthrough (numerical) ➜ `RandomForestClassifier(n_estimators=200, random_state=42)`
4. **Training:** `model.fit(X_train, y_train)`, training set only ({len(X_train):,} sessions)
5. **Prediction:** `model.predict(X_test)` ({len(X_test):,} sessions)
6. **Evaluation:** accuracy and error rate = 1 - accuracy
""")

    st.write(
        f"**Interpretation:** The model classifies {accuracy:.2%} of the test sessions correctly. "
        f"Because the classes are imbalanced, this result should be compared with the baseline of "
        f"{baseline:.2%}: the model improves the accuracy by {(accuracy - baseline) * 100:.2f} percentage points."
    )
    st.info(
        "**Data leakage check:** duplicates removed before the split · stratified split · encoder and "
        "model fitted inside one Pipeline on the training set only · test set used only for evaluation · "
        "feature importance and correlation calculated on the training set. "
        "The results above are the real test performance."
    )

# ===========================================================================
# TAB 6 - MAKE A PREDICTION
# ===========================================================================
with tab6:
    st.header("Make a Prediction")

    p1, p2 = st.columns(2)
    p1.metric("Model accuracy", f"{accuracy:.2%}")
    p2.metric("Model error rate", f"{error_rate:.2%}")

    st.write(
        "Enter the session information and press **Predict**. Default values are the medians "
        "(numerical) and the most frequent values (categorical) of the training set. "
        "The input ranges are limited to the values seen in the training set."
    )

    MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    def number_box(col, container):
        """Numerical giriş: sınırlar ve varsayılan değer training set'ten alınır."""
        low, high, median = X_train[col].min(), X_train[col].max(), X_train[col].median()
        if col in ["Administrative", "Informational", "ProductRelated"]:  # sayfa sayıları tam sayı
            return container.number_input(col, int(low), int(high), int(median), step=1, help=DESCRIPTIONS[col])
        return container.number_input(col, float(low), float(high), float(round(median, 2)), help=DESCRIPTIONS[col])

    def choice_box(col, container, options):
        """Categorical giriş: varsayılan değer training set'te en sık görülen değer."""
        default = options.index(X_train[col].mode()[0])
        return container.selectbox(col, options, index=default, help=DESCRIPTIONS[col])

    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        inputs = {}
        inputs["Administrative"] = number_box("Administrative", a)
        inputs["Administrative_Duration"] = number_box("Administrative_Duration", a)
        inputs["Informational"] = number_box("Informational", b)
        inputs["Informational_Duration"] = number_box("Informational_Duration", b)
        inputs["ProductRelated"] = number_box("ProductRelated", c)
        inputs["ProductRelated_Duration"] = number_box("ProductRelated_Duration", c)

        bounce_median = round(float(X_train["BounceRates"].median()), 3)
        exit_median = round(float(X_train["ExitRates"].median()), 3)
        inputs["BounceRates"] = a.slider("BounceRates", 0.0, 0.2, bounce_median, step=0.001, format="%.3f", help=DESCRIPTIONS["BounceRates"])
        inputs["ExitRates"] = b.slider("ExitRates", 0.0, 0.2, exit_median, step=0.001, format="%.3f", help=DESCRIPTIONS["ExitRates"])
        inputs["PageValues"] = number_box("PageValues", c)

        inputs["SpecialDay"] = a.select_slider("SpecialDay", options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], value=0.0, help=DESCRIPTIONS["SpecialDay"])
        inputs["Month"] = choice_box("Month", b, MONTH_ORDER)
        inputs["Weekend"] = choice_box("Weekend", c, [False, True])
        inputs["VisitorType"] = choice_box("VisitorType", a, sorted(X_train["VisitorType"].unique()))
        inputs["TrafficType"] = choice_box("TrafficType", b, sorted(X_train["TrafficType"].unique()))
        inputs["OperatingSystems"] = choice_box("OperatingSystems", c, sorted(X_train["OperatingSystems"].unique()))
        inputs["Browser"] = choice_box("Browser", a, sorted(X_train["Browser"].unique()))
        inputs["Region"] = choice_box("Region", b, sorted(X_train["Region"].unique()))

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        # Girdileri eğitimdeki sütun adları ve sırasıyla tek satırlık DataFrame'e çevir
        user_df = pd.DataFrame([inputs])[FEATURES]

        # Aynı eğitilmiş Pipeline: önce encoder, sonra model
        prediction = model.predict(user_df)[0]
        probabilities = model.predict_proba(user_df)[0]
        prob = dict(zip(model.classes_, probabilities))

        if prediction:
            st.success(f"**Prediction: Purchase (True)** - probability {prob[True]:.1%}")
        else:
            st.warning(f"**Prediction: No purchase (False)** - probability {prob[False]:.1%}")

        prob_df = pd.DataFrame({
            "Class": ["False (no purchase)", "True (purchase)"],
            "Probability (%)": [prob[False] * 100, prob[True] * 100],
        })
        st.bar_chart(prob_df, x="Class", y="Probability (%)", horizontal=True)
        st.caption("The probability is the share of the 200 trees that vote for each class.")
