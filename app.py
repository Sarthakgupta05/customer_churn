from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)


DATA_FILE = Path(__file__).with_name("Telco-Customer-Churn.csv")
REMOTE_DATA_URL = "https://drive.google.com/uc?id=1IwOd7sWfcO4uerxIg9IvjcfOFoeDsEfn"

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "Tenure_Group",
]

NUMERIC_SCALE_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Total_Services_Subscribed",
    "Avg_Price_Per_Service",
]

MODEL_INPUT_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def tenure_group(tenure: int) -> str:
    if tenure <= 12:
        return "New_Customer"
    if tenure <= 24:
        return "Experienced"
    if tenure <= 48:
        return "Loyal"
    return "Very_Loyal"


def normalize_input_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    data["TotalCharges"] = data["TotalCharges"].replace(" ", "0.0").astype(float)
    data["SeniorCitizen"] = data["SeniorCitizen"].astype(str)
    data["tenure"] = data["tenure"].astype(int)
    data["MonthlyCharges"] = data["MonthlyCharges"].astype(float)

    data["Tenure_Group"] = data["tenure"].apply(tenure_group)
    data["Total_Services_Subscribed"] = data[SERVICE_COLS].eq("Yes").sum(axis=1)
    data["Avg_Price_Per_Service"] = (
        data["MonthlyCharges"] / (data["Total_Services_Subscribed"] + 1)
    )

    return data


@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE)
    return pd.read_csv(REMOTE_DATA_URL)


@st.cache_resource(show_spinner="Training churn model...")
def train_model():
    df = normalize_input_frame(load_raw_data())

    y = df["Churn"].replace({"Yes": 1, "No": 0}).astype(int)
    x = df.drop(columns=["Churn"])

    x = pd.get_dummies(x, columns=CATEGORICAL_COLS, drop_first=True)

    scaler = MinMaxScaler()
    x[NUMERIC_SCALE_COLS] = scaler.fit_transform(x[NUMERIC_SCALE_COLS])

    feature_columns = x.columns.tolist()

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    smote = SMOTE(random_state=42)
    x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train_smote, y_train_smote)

    y_prob = model.predict_proba(x_test)[:, 1]
    best_threshold = 0.5
    min_cost = float("inf")
    default_cost = None

    for threshold in np.linspace(0, 1, 101):
        y_pred_threshold = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_threshold).ravel()
        total_cost = (fn * 500) + (fp * 50) + (tp * 50)
        if np.isclose(threshold, 0.5):
            default_cost = total_cost
        if total_cost < min_cost:
            min_cost = total_cost
            best_threshold = float(threshold)

    y_pred = (y_prob >= best_threshold).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "best_threshold": best_threshold,
        "min_cost": float(min_cost),
        "default_cost": float(default_cost) if default_cost is not None else None,
    }

    feature_importance = (
        pd.DataFrame(
            {"feature": feature_columns, "importance": model.feature_importances_}
        )
        .sort_values("importance", ascending=False)
        .head(10)
    )

    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "processed_data": df,
    }


def build_model_features(input_df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    features = normalize_input_frame(input_df)
    features = pd.get_dummies(features, columns=CATEGORICAL_COLS, drop_first=True)
    features = features.reindex(columns=artifacts["feature_columns"], fill_value=0)
    features[NUMERIC_SCALE_COLS] = artifacts["scaler"].transform(
        features[NUMERIC_SCALE_COLS]
    )
    return features


def classify_risk(probability: float, threshold: float) -> str:
    if probability >= max(0.8, threshold):
        return "High"
    if probability >= threshold:
        return "Moderate"
    return "Low"


def enforce_service_consistency(record: dict) -> dict:
    cleaned = record.copy()

    if cleaned["PhoneService"] == "No":
        cleaned["MultipleLines"] = "No phone service"

    if cleaned["InternetService"] == "No":
        for col in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]:
            cleaned[col] = "No internet service"

    return cleaned


artifacts = train_model()
raw_df = load_raw_data()
processed_df = artifacts["processed_data"]
metrics = artifacts["metrics"]

st.title("Customer Churn Prediction App")
st.caption(
    "Streamlit deployment for the churn notebook, using the same feature engineering with a faster deployment-friendly RandomForest model."
)

metric_cols = st.columns(5)
metric_cols[0].metric("Customers", f"{len(raw_df):,}")
metric_cols[1].metric("Churn rate", f"{raw_df['Churn'].eq('Yes').mean():.1%}")
metric_cols[2].metric("Validation accuracy", f"{metrics['accuracy']:.1%}")
metric_cols[3].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
metric_cols[4].metric("Decision threshold", f"{metrics['best_threshold']:.2f}")

tabs = st.tabs(["Single prediction", "Batch prediction", "Dataset overview"])

with tabs[0]:
    st.subheader("Predict churn for one customer")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

        with col2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

        with col3:
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges", min_value=0.0, max_value=200.0, value=70.0, step=0.5
            )
            total_charges = st.number_input(
                "Total Charges", min_value=0.0, max_value=10000.0, value=850.0, step=1.0
            )

        submitted = st.form_submit_button("Predict churn risk")

    if submitted:
        record = enforce_service_consistency(
            {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        )

        model_input = build_model_features(pd.DataFrame([record]), artifacts)
        churn_probability = float(artifacts["model"].predict_proba(model_input)[0, 1])
        churn_prediction = int(churn_probability >= metrics["best_threshold"])
        risk_band = classify_risk(churn_probability, metrics["best_threshold"])

        result_cols = st.columns(3)
        result_cols[0].metric("Churn probability", f"{churn_probability:.1%}")
        result_cols[1].metric("Predicted class", "Churn" if churn_prediction else "No churn")
        result_cols[2].metric("Risk level", risk_band)

        if churn_prediction:
            st.error("This customer is likely to churn. A retention action is recommended.")
        else:
            st.success("This customer looks relatively stable based on the current model.")

        st.write(
            f"Prediction threshold in use: {metrics['best_threshold']:.2f}. "
            f"This threshold was selected from the validation set using the notebook's business-cost logic."
        )

with tabs[1]:
    st.subheader("Score a CSV file")
    st.write(
        "Upload a CSV with the raw model input columns. Extra columns are preserved in the output."
    )
    st.code(", ".join(MODEL_INPUT_COLS), language="text")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        missing_cols = [col for col in MODEL_INPUT_COLS if col not in batch_df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {', '.join(missing_cols)}")
        else:
            batch_inputs = batch_df[MODEL_INPUT_COLS].copy()
            batch_inputs = batch_inputs.apply(
                lambda row: pd.Series(enforce_service_consistency(row.to_dict())), axis=1
            )
            batch_features = build_model_features(batch_inputs, artifacts)
            batch_prob = artifacts["model"].predict_proba(batch_features)[:, 1]

            output_df = batch_df.copy()
            output_df["churn_probability"] = batch_prob
            output_df["churn_prediction"] = np.where(
                batch_prob >= metrics["best_threshold"], "Churn", "No Churn"
            )
            output_df["risk_level"] = [
                classify_risk(prob, metrics["best_threshold"]) for prob in batch_prob
            ]

            st.dataframe(output_df.head(50), use_container_width=True)

            csv_bytes = output_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download scored CSV",
                data=csv_bytes,
                file_name="customer_churn_predictions.csv",
                mime="text/csv",
            )

with tabs[2]:
    st.subheader("Dataset overview")

    overview_cols = st.columns(2)
    with overview_cols[0]:
        st.write("Churn by contract type")
        contract_summary = (
            raw_df.groupby(["Contract", "Churn"]).size().unstack(fill_value=0)
        )
        st.bar_chart(contract_summary)

    with overview_cols[1]:
        st.write("Top model drivers")
        importance_chart = artifacts["feature_importance"].set_index("feature")
        st.bar_chart(importance_chart)

    st.write("Sample records")
    st.dataframe(processed_df.head(20), use_container_width=True)

    if metrics["default_cost"] is not None:
        st.write(
            f"Estimated validation-set business cost at threshold 0.50: ${metrics['default_cost']:,.0f}  "
            f"|  optimized threshold cost: ${metrics['min_cost']:,.0f}"
        )
