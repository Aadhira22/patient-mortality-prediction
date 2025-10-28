# ===============================================================
# Patient Mortality Dashboard (Streamlit)
# ===============================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.impute import SimpleImputer

# ---------------------------------------------------------------
# Basic Page Setup
# ---------------------------------------------------------------
st.set_page_config(page_title="Patient Mortality Dashboard", layout="wide")
st.title("Patient Survival Prediction Dashboard")
st.write(
    "Use this tool to explore patient characteristics and build a model "
    "that estimates the chance of in-hospital mortality."
)

# ---------------------------------------------------------------
# Load data
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("dataset.csv")

df = load_data()

# Quick summary in the sidebar
st.sidebar.header("Dataset Overview")
st.sidebar.write(f"Total Rows: **{len(df)}**")
st.sidebar.write(f"Number of Columns: **{len(df.columns)}**")

# ---------------------------------------------------------------
# Simple Cleaning
# ---------------------------------------------------------------
# Fill a few known numeric fields if missing
for col in ["bmi", "height", "weight"]:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# Some common categorical fields — make sure they're encoded + cleaned
categorical_initial = [
    "ethnicity", "gender", "icu_admit_source",
    "icu_stay_type", "icu_type", "elective_surgery"
]

le = LabelEncoder()
for col in categorical_initial:
    if col in df.columns:
        # Replace missing with most common
        df[col].fillna(df[col].mode(dropna=True)[0], inplace=True)
        df[col] = le.fit_transform(df[col].astype(str))

# ---------------------------------------------------------------
# Sidebar Filter: Age
# ---------------------------------------------------------------
st.sidebar.subheader("🔍 Filter Data")

min_age = int(df["age"].min())
max_age = int(df["age"].max())

# Age range selector
age_filter = st.sidebar.slider(
    "Age Range",
    min_age, max_age,
    (min(30, min_age), max(80, max_age))
)

# Keep only data within the chosen age window
filtered_df = df[(df["age"] >= age_filter[0]) & (df["age"] <= age_filter[1])]

# ---------------------------------------------------------------
# Show some status info after filtering
# ---------------------------------------------------------------
st.markdown("### Data Status")

c1, c2, c3 = st.columns(3)
c1.metric("Original Count", len(df))
c2.metric("After Filter", len(filtered_df))
c3.metric("Columns", len(filtered_df.columns))

if filtered_df.empty:
    st.error("No records match your filters. Try opening up the range.")
    st.stop()

st.write("Preview of the filtered data:")
st.dataframe(filtered_df.head())

# ---------------------------------------------------------------
# Exploratory Data Checks
# ---------------------------------------------------------------
st.subheader("Quick Exploratory Charts")

left, right = st.columns(2)

with left:
    fig1, ax1 = plt.subplots(figsize=(4.5, 3))
    sns.countplot(x="hospital_death", data=filtered_df, ax=ax1)
    ax1.set_title("Hospital Mortality")
    st.pyplot(fig1)

with right:
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.histplot(
        data=filtered_df,
        x="age",
        hue="hospital_death",
        bins=20,
        multiple="stack",
        ax=ax2
    )
    ax2.set_title("Age vs Mortality")
    st.pyplot(fig2)

# ---------------------------------------------------------------
# Build Simple Logistic Regression Model
# ---------------------------------------------------------------
st.subheader("Predictive Model (Logistic Regression)")

# Separate inputs vs target
X = filtered_df.drop(
    ["hospital_death", "encounter_id", "patient_id"],
    axis=1, errors="ignore"
)
y = filtered_df["hospital_death"]

# Get rid of columns with no data at all
X = X.dropna(axis=1, how="all")

# Identify numeric + categorical
numeric_cols = X.select_dtypes(include=["float64", "int64"]).columns
categorical_cols = X.select_dtypes(exclude=["float64", "int64"]).columns

# Quick cleanup — impute missing
num_imp = SimpleImputer(strategy="median")
cat_imp = SimpleImputer(strategy="most_frequent")

if len(numeric_cols) > 0:
    X[numeric_cols] = num_imp.fit_transform(X[numeric_cols])

if len(categorical_cols) > 0:
    X[categorical_cols] = cat_imp.fit_transform(X[categorical_cols])

# Encode any remaining categorical vars
for col in categorical_cols:
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))

# If we're filtering too much, stop early
if X.shape[0] < 50:
    st.error(
        "Not enough rows remain after filtering/cleaning to train the model. "
        "Try widening the filter."
    )
    st.stop()

# Standardize numeric inputs
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Fit simple logistic regression
model = LogisticRegression(max_iter=1000)
model.fit(Xtrain, ytrain)

# Predictions
preds = model.predict(Xtest)
pred_probs = model.predict_proba(Xtest)[:, 1]

# Evaluate
acc = accuracy_score(ytest, preds)
roc = roc_auc_score(ytest, pred_probs)

m1, m2 = st.columns(2)
m1.metric("Accuracy", f"{acc:.2f}")
m2.metric("ROC-AUC", f"{roc:.2f}")

# ---------------------------------------------------------------
# Feature Importance View
# ---------------------------------------------------------------
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

# Sort by absolute impact
importance["abs"] = importance["Coefficient"].abs()
importance = importance.sort_values("abs", ascending=False)

# Only show top N for readability
TOP_N = 20
top_features = importance.head(TOP_N)

st.subheader(f"Top {TOP_N} Most Influential Features")

fig3, ax3 = plt.subplots(figsize=(6, 6))
sns.barplot(
    data=top_features,
    x="Coefficient",
    y="Feature",
    ax=ax3
)
ax3.set_title("Feature Importance")
plt.tight_layout()
st.pyplot(fig3)

# ---------------------------------------------------------------
# Footer
# ---------------------------------------------------------------
st.markdown("---")
st.caption("Built with Streamlit + scikit-learn")
