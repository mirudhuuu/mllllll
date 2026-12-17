"""
ML Algorithm Comparison App (Streamlit)
---------------------------------------
Upload any CSV / Excel dataset -> pick the target column -> train several
ML algorithms -> compare their performance -> download the best model.

Run with:  streamlit run app.py
"""

import io
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")

st.set_page_config(page_title="ML Algorithm Comparison", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# 1. Model catalogues
# ----------------------------------------------------------------------------
def get_classifiers(seed):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(random_state=seed),
    }


def get_regressors(seed):
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=5000),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=seed),
        "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
        "SVR": SVR(),
    }


# ----------------------------------------------------------------------------
# 2. Helper functions
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes, file_name):
    """Read an uploaded CSV or Excel file into a DataFrame."""
    buffer = io.BytesIO(file_bytes)
    if file_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)
    return pd.read_csv(buffer)


def guess_task(y):
    """Guess classification vs regression from the target column."""
    if y.dtype == "object" or str(y.dtype) == "category" or y.dtype == "bool":
        return "Classification"
    if y.nunique() <= 15:  # few distinct numeric values -> probably classes
        return "Classification"
    return "Regression"


def clean_features(X):
    """
    Make the feature table safe for scikit-learn:
      - dates      -> year / month / day / day-of-week numbers
      - text cols  -> every value converted to a string (fixes the
                      'uniformly strings or numbers' error), blanks kept as NaN
      - booleans   -> 0 / 1
    """
    X = X.copy()
    for c in list(X.columns):
        s = X[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            X[f"{c}_year"] = s.dt.year
            X[f"{c}_month"] = s.dt.month
            X[f"{c}_day"] = s.dt.day
            X[f"{c}_dayofweek"] = s.dt.dayofweek
            X = X.drop(columns=c)
        elif pd.api.types.is_bool_dtype(s):
            X[c] = s.astype(int)
        elif not pd.api.types.is_numeric_dtype(s):
            X[c] = s.astype(str).where(s.notna(), np.nan)
    return X


def suggest_features(df, target):
    """
    Pick sensible default features. Skips columns that only add noise:
    unique ID columns, constant columns and text columns with too many
    different values (names, emails, card numbers, ...).
    Returns (kept_columns, {dropped_column: reason}).
    """
    keep, dropped = [], {}
    n = len(df)
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun <= 1:
            dropped[c] = "constant / empty"
        elif pd.api.types.is_datetime64_any_dtype(s):
            keep.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            if pd.api.types.is_integer_dtype(s) and nun == n and n > 20:
                dropped[c] = "unique ID"
            else:
                keep.append(c)
        elif nun > 50 or nun > 0.5 * n:
            dropped[c] = "too many unique text values"
        else:
            keep.append(c)
    return keep, dropped


def build_preprocessor(X):
    """Impute + scale numeric columns, impute + one-hot encode categorical ones."""
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


# ----------------------------------------------------------------------------
# 3. Sidebar - upload data
# ----------------------------------------------------------------------------
st.title("📊 ML Algorithm Comparison App")
st.caption("Upload a dataset, choose the target column, and compare machine learning algorithms.")

with st.sidebar:
    st.header("1️⃣ Upload dataset")
    uploaded = st.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])

if uploaded is None:
    st.info("👈 Upload a dataset from the sidebar to get started.")
    st.stop()

df = load_data(uploaded.getvalue(), uploaded.name)

# ----------------------------------------------------------------------------
# 4. Data overview
# ----------------------------------------------------------------------------
st.subheader(f"Dataset: {uploaded.name}")
c1, c2, c3 = st.columns(3)
c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Missing values", int(df.isna().sum().sum()))

with st.expander("Preview data", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)
with st.expander("Column info & missing values"):
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    st.dataframe(info, use_container_width=True)

# ----------------------------------------------------------------------------
# 5. Sidebar - settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("2️⃣ Select target")
    target = st.selectbox("Target column", df.columns, index=len(df.columns) - 1)

    task_guess = guess_task(df[target].dropna())
    task = st.radio(
        "Problem type",
        ["Classification", "Regression"],
        index=0 if task_guess == "Classification" else 1,
        help="Auto-detected from the target column. Change it if it is wrong.",
    )

    feature_options = [c for c in df.columns if c != target]
    suggested, dropped_cols = suggest_features(df, target)
    features = st.multiselect(
        "Feature columns", feature_options, default=suggested,
        help="ID-like and high-cardinality text columns are removed by default.",
    )
    if dropped_cols:
        st.caption(
            "Auto-excluded: "
            + ", ".join(f"{k} ({v})" for k, v in dropped_cols.items())
        )

    st.header("3️⃣ Training settings")
    test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
    cv_folds = st.slider("Cross-validation folds", 2, 10, 5)
    seed = st.number_input("Random seed", value=42, step=1)

    catalogue = get_classifiers(int(seed)) if task == "Classification" else get_regressors(int(seed))
    chosen = st.multiselect("Algorithms to compare", list(catalogue), default=list(catalogue))

    train_btn = st.button("🚀 Train models", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------
# 6. Training
# ----------------------------------------------------------------------------
if train_btn:
    if not features or not chosen:
        st.error("Select at least one feature and one algorithm.")
        st.stop()

    data = df[features + [target]].dropna(subset=[target]).copy()
    X, y = clean_features(data[features]), data[target]

    label_encoder = None
    if task == "Classification":
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y.astype(str)), index=y.index)
    else:
        y = pd.to_numeric(y, errors="coerce")
        keep = y.notna()
        X, y = X[keep], y[keep]

    # Stratified split keeps class balance (only possible if every class has >= 2 rows)
    stratify = None
    if task == "Classification" and y.value_counts().min() >= 2:
        stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(seed), stratify=stratify
    )

    if task == "Classification":
        cv = StratifiedKFold(cv_folds, shuffle=True, random_state=int(seed)) \
            if y_train.value_counts().min() >= cv_folds else KFold(cv_folds, shuffle=True, random_state=int(seed))
        cv_scoring = "accuracy"
    else:
        cv = KFold(cv_folds, shuffle=True, random_state=int(seed))
        cv_scoring = "r2"

    results, fitted, predictions = [], {}, {}
    progress = st.progress(0.0, text="Training...")

    for i, name in enumerate(chosen):
        progress.progress(i / len(chosen), text=f"Training {name} ...")
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", catalogue[name])])
        try:
            start = time.time()
            pipe.fit(X_train, y_train)
            train_time = time.time() - start
            pred = pipe.predict(X_test)
            cv_score = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cv_scoring).mean()

            if task == "Classification":
                row = {
                    "Model": name,
                    "Accuracy": accuracy_score(y_test, pred),
                    "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                    "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                    "F1-score": f1_score(y_test, pred, average="weighted", zero_division=0),
                    f"CV {cv_scoring}": cv_score,
                    "Train time (s)": train_time,
                }
            else:
                row = {
                    "Model": name,
                    "R2": r2_score(y_test, pred),
                    "MAE": mean_absolute_error(y_test, pred),
                    "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                    f"CV {cv_scoring}": cv_score,
                    "Train time (s)": train_time,
                }
            results.append(row)
            fitted[name] = pipe
            predictions[name] = pred
        except Exception as e:  # one failing model should not stop the rest
            st.warning(f"{name} failed: {e}")

    progress.progress(1.0, text="Done!")

    if not results:
        st.error("No model could be trained. Check your data.")
        st.stop()

    st.session_state["out"] = {
        "task": task,
        "results": pd.DataFrame(results),
        "fitted": fitted,
        "predictions": predictions,
        "y_test": y_test.reset_index(drop=True),
        "label_encoder": label_encoder,
        "features": features,
        "target": target,
    }

# ----------------------------------------------------------------------------
# 7. Show results
# ----------------------------------------------------------------------------
if "out" in st.session_state:
    out = st.session_state["out"]
    res, task = out["results"], out["task"]
    main_metric = "Accuracy" if task == "Classification" else "R2"

    res = res.sort_values(main_metric, ascending=False).reset_index(drop=True)
    best = res.loc[0, "Model"]

    st.divider()
    st.header("📈 Results")
    st.success(f"🏆 Best model: **{best}** ({main_metric} = {res.loc[0, main_metric]:.4f})")
    st.dataframe(
        res.style.format({c: "{:.4f}" for c in res.columns if c != "Model"})
        .highlight_max(subset=[main_metric], color="#c6efce"),
        use_container_width=True,
    )

    # Bar chart comparing models
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(res["Model"][::-1], res[main_metric][::-1], color="#4c78a8")
    ax.set_xlabel(main_metric)
    ax.set_title(f"Model comparison - {main_metric}")
    for i, v in enumerate(res[main_metric][::-1]):
        ax.text(v, i, f" {v:.3f}", va="center")
    st.pyplot(fig)

    # Detailed view of one model
    st.subheader("🔍 Inspect a model")
    pick = st.selectbox("Model", res["Model"], index=0)
    pred, y_test = out["predictions"][pick], out["y_test"]

    fig2, ax2 = plt.subplots(figsize=(5, 4))
    if task == "Classification":
        le = out["label_encoder"]
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=le.classes_, ax=ax2, cmap="Blues"
        )
        ax2.set_title(f"Confusion matrix - {pick}")
    else:
        ax2.scatter(y_test, pred, alpha=0.6)
        lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
        ax2.plot(lims, lims, "r--")
        ax2.set_xlabel("Actual")
        ax2.set_ylabel("Predicted")
        ax2.set_title(f"Actual vs Predicted - {pick}")
    st.pyplot(fig2)

    # Downloads
    st.subheader("⬇️ Downloads")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download results (CSV)", res.to_csv(index=False).encode(), "model_comparison.csv", "text/csv"
    )
    model_buf = io.BytesIO()
    joblib.dump(
        {"model": out["fitted"][best], "label_encoder": out["label_encoder"],
         "features": out["features"], "target": out["target"]},
        model_buf,
    )
    d2.download_button(
        f"Download best model ({best})", model_buf.getvalue(), "best_model.joblib",
        "application/octet-stream",
    )
