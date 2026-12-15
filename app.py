import json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# 1. Page Configuration
st.set_page_config(
    page_title="Surface Crack Classification Dashboard",
    page_icon="🔍",
    layout="wide",
)

IMG_SIZE = (128, 128)
MODEL_PATH = "crack_classifier.keras"
EVAL_PATH = "eval_results.json"


# 2. Load Model & Evaluation Data with Caching
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_eval_data():
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


try:
    model = load_model()
    eval_data = load_eval_data()
except Exception as e:
    st.error(
        f"Failed to load the model or evaluation file. Make sure `{MODEL_PATH}` and `{EVAL_PATH}` are in the same directory.\n\nError: {e}"
    )
    st.stop()

y_true = np.array(eval_data["y_true"])
y_probs = np.array(eval_data["y_probs"])
history = eval_data["history"]

# 3. Sidebar Controls
st.sidebar.title("⚙️ Controls")
threshold = st.sidebar.slider(
    "Decision Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Adjusting the threshold updates predictions, confusion matrix, and metrics in real time.",
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Model:** MobileNetV2 (Transfer Learning)\n\n"
    "**Classes:**\n"
    "- `Negative`: Normal Surface\n"
    "- `Positive`: Cracked Surface"
)

# Main Title
st.title("🔍 Surface Crack Classification Dashboard (Plotly + Streamlit)")

tab1, tab2 = st.tabs(["📸 Live Image Inference", "📊 Model Evaluation"])

# ==========================================
# Tab 1: Live Image Inference
# ==========================================
with tab1:
    uploaded_file = st.file_uploader(
        "Upload a concrete surface image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        col_img, col_res = st.columns([1, 1.3])

        image = Image.open(uploaded_file).convert("RGB")
        with col_img:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        # Preprocess image (preprocess_input is built into the saved model)
        img_resized = image.resize(IMG_SIZE)
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        prob_positive = float(model.predict(img_batch, verbose=0)[0][0])
        prob_negative = 1.0 - prob_positive
        is_cracked = prob_positive >= threshold

        with col_res:
            if is_cracked:
                st.error("### ⚠️ Prediction: Cracked (Positive)")
            else:
                st.success("### ✅ Prediction: Normal (Negative)")

            # Interactive Gauge Chart (Plotly)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_positive * 100,
                    number={"suffix": "%"},
                    title={"text": "Crack Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#EF553B" if is_cracked else "#00CC96"},
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "thickness": 0.75,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Confidence Scores Bar Chart (Plotly)
            prob_df = pd.DataFrame(
                {
                    "Class": ["Normal (Negative)", "Cracked (Positive)"],
                    "Confidence (%)": [prob_negative * 100, prob_positive * 100],
                }
            )
            fig_bar = px.bar(
                prob_df,
                x="Confidence (%)",
                y="Class",
                orientation="h",
                color="Class",
                color_discrete_map={
                    "Normal (Negative)": "#00CC96",
                    "Cracked (Positive)": "#EF553B",
                },
                text_auto=".2f",
                range_x=[0, 105],
                title="Class Confidence Distribution",
            )
            fig_bar.update_layout(showlegend=False, height=220, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("Upload an image from `dataset_subset/val` or any wall surface to test live classification.")

# ==========================================
# Tab 2: Model Evaluation
# ==========================================
with tab2:
    y_pred = (y_probs >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    # KPI Metrics Row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{acc*100:.2f}%")
    m2.metric("Precision", f"{prec*100:.2f}%")
    m3.metric("Recall", f"{rec*100:.2f}%")
    m4.metric("F1-Score", f"{f1*100:.2f}%")
    m5.metric("ROC-AUC", f"{roc_auc:.4f}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    # Interactive Confusion Matrix
    with c1:
        cm = confusion_matrix(y_true, y_pred)
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Pred: Normal", "Pred: Cracked"],
            y=["Actual: Normal", "Actual: Cracked"],
            title=f"Confusion Matrix (Threshold = {threshold:.2f})",
        )
        fig_cm.update_layout(xaxis_title="Predicted Label", yaxis_title="True Label")
        st.plotly_chart(fig_cm, use_container_width=True)

    # Interactive ROC Curve
    with c2:
        idx = np.argmin(np.abs(thresholds_roc - threshold))
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC Curve (AUC = {roc_auc:.4f})",
                line=dict(color="#636EFA", width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier",
                line=dict(color="gray", dash="dash"),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[fpr[idx]],
                y=[tpr[idx]],
                mode="markers",
                name=f"Current Threshold ({threshold:.2f})",
                marker=dict(color="#EF553B", size=12),
            )
        )
        fig_roc.update_layout(
            title="Interactive ROC Curve",
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (TPR)",
            legend=dict(x=0.55, y=0.05),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    # Training History Curves (Accuracy & Loss)
    st.markdown("---")
    epochs_range = list(range(1, len(history["accuracy"]) + 1))
    h1, h2 = st.columns(2)

    with h1:
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(x=epochs_range, y=history["accuracy"], mode="lines+markers", name="Train Accuracy"))
        fig_acc.add_trace(go.Scatter(x=epochs_range, y=history["val_accuracy"], mode="lines+markers", name="Val Accuracy"))
        fig_acc.update_layout(title="Training & Validation Accuracy", xaxis_title="Epoch", yaxis_title="Accuracy")
        st.plotly_chart(fig_acc, use_container_width=True)

    with h2:
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(x=epochs_range, y=history["loss"], mode="lines+markers", name="Train Loss"))
        fig_loss.add_trace(go.Scatter(x=epochs_range, y=history["val_loss"], mode="lines+markers", name="Val Loss"))
        fig_loss.update_layout(title="Training & Validation Loss", xaxis_title="Epoch", yaxis_title="Loss")
        st.plotly_chart(fig_loss, use_container_width=True)
# python -m streamlit run app.py