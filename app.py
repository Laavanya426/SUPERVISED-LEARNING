import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import zipfile
import io
import time
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import (
    mean_squared_error, r2_score, accuracy_score, f1_score, confusion_matrix, roc_curve, auc
)
from sklearn.linear_model import LinearRegression, BayesianRidge, LogisticRegression, Perceptron
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

# --- Page Configuration ---
st.set_page_config(page_title="Supervised ML Workbench", layout="wide")
st.title("Supervised Learning Multi-Modal Workbench")
st.markdown("End-to-end **Regression & Classification** suite supporting **Numerical**, **Image**, and **Live** datasets.")

# --- Helper Functions ---
def run_gradient_descent(X, y, lr=0.05, epochs=150):
    m, n = X.shape
    w = np.zeros(n)
    b = 0.0
    losses = []
    for _ in range(epochs):
        y_pred = np.dot(X, w) + b
        error = y_pred - y
        loss = np.mean(error ** 2)
        losses.append(loss)
        dw = (2 / m) * np.dot(X.T, error)
        db = (2 / m) * np.sum(error)
        w -= lr * dw
        b -= lr * db
    return w, b, losses

def extract_image_features(img: Image.Image):
    img_rgb = img.convert("RGB").resize((64, 64))
    arr = np.array(img_rgb, dtype=np.float32) / 255.0
    # Color statistics + histogram features
    means = arr.mean(axis=(0, 1))
    stds = arr.std(axis=(0, 1))
    hist_r = np.histogram(arr[:, :, 0], bins=8, range=(0, 1))[0] / (64 * 64)
    hist_g = np.histogram(arr[:, :, 1], bins=8, range=(0, 1))[0] / (64 * 64)
    hist_b = np.histogram(arr[:, :, 2], bins=8, range=(0, 1))[0] / (64 * 64)
    # Edge/gradient intensity proxy
    gx = np.abs(np.diff(arr.mean(axis=2), axis=1)).mean()
    gy = np.abs(np.diff(arr.mean(axis=2), axis=0)).mean()
    features = np.concatenate([means, stds, hist_r, hist_g, hist_b, [gx, gy]])
    brightness_target = float(arr.mean() * 100.0)
    return features, brightness_target

def generate_demo_tabular(n_samples=250):
    X, y_clf = make_classification(
        n_samples=n_samples, n_features=5, n_informative=4,
        n_redundant=1, n_classes=2, random_state=42
    )
    rng = np.random.default_rng(42)
    y_reg = 3.5 * X[:, 0] - 2.1 * X[:, 1] + 1.8 * X[:, 2] + rng.normal(0, 1.5, n_samples) + 50
    cols = ["Feature_1", "Feature_2", "Feature_3", "Feature_4", "Feature_5"]
    df = pd.DataFrame(X, columns=cols)
    df["Continuous_Target"] = y_reg
    df["Class_Target"] = y_clf
    return df

# --- Sidebar Controls ---
st.sidebar.header("Hyperparameters & Settings")
test_size = st.sidebar.slider("Test Split Ratio", 0.1, 0.4, 0.25, 0.05)
gd_lr = st.sidebar.select_slider("Gradient Descent Learning Rate (α)", options=[0.001, 0.01, 0.05, 0.1, 0.2], value=0.05)
gd_epochs = st.sidebar.slider("Gradient Descent Epochs", 50, 500, 150, 25)
svm_kernel = st.sidebar.selectbox("SVM Kernel", ["rbf", "linear", "poly"])
tree_depth = st.sidebar.slider("Decision Tree Max Depth", 2, 10, 3)
rf_trees = st.sidebar.slider("Random Forest Estimators", 10, 200, 100, 10)

# --- 3 Input Tabs ---
tab1, tab2, tab3 = st.tabs([
    "1. Numerical Dataset (CSV)",
    "2. Image Dataset (ZIP / Images)",
    "3. Live Dataset (Stream & Simulator)"
])

X_data, y_reg_data, y_clf_data, feature_names = None, None, None, None
input_mode = None

# ==========================================
# TAB 1: NUMERICAL DATASET
# ==========================================
with tab1:
    st.subheader("Upload Numerical Dataset (CSV)")
    col_u1, col_u2 = st.columns([2, 1])
    with col_u1:
        csv_file = st.file_uploader("Upload a CSV file", type=["csv"], key="csv_up")
    with col_u2:
        use_demo_csv = st.checkbox("Use Built-in Sample Dataset", value=(csv_file is None))

    df = None
    if csv_file is not None:
        df = pd.read_csv(csv_file)
    elif use_demo_csv:
        df = generate_demo_tabular()
        st.info("Loaded built-in synthetic clinical/sensor dataset (250 rows).")

    if df is not None:
        st.dataframe(df.head(5), use_container_width=True)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        all_cols = df.columns.tolist()

        if len(num_cols) >= 2:
            c1, c2, c3 = st.columns(3)
            with c1:
                reg_col = st.selectbox("Regression Target (Continuous)", num_cols, index=max(0, len(num_cols) - 2))
            with c2:
                clf_candidates = [c for c in all_cols if c != reg_col]
                clf_col = st.selectbox("Classification Target (Discrete)", clf_candidates, index=len(clf_candidates) - 1)
            with c3:
                default_feats = [c for c in num_cols if c not in [reg_col, clf_col]]
                selected_feats = st.multiselect("Input Features (X)", default_feats, default=default_feats)

            if len(selected_feats) >= 1:
                clean_df = df[selected_feats + [reg_col, clf_col]].dropna()
                X_data = clean_df[selected_feats].values
                y_reg_data = clean_df[reg_col].values.astype(float)
                le = LabelEncoder()
                y_clf_data = le.fit_transform(clean_df[clf_col].astype(str))
                feature_names = selected_feats
                input_mode = "Numerical"

# ==========================================
# TAB 2: IMAGE DATASET
# ==========================================
with tab2:
    st.subheader("Upload Image Dataset")
    st.caption("Upload a **ZIP file** containing class subfolders (e.g., `normal/`, `abnormal/`) OR upload multiple labeled images (prefix filename with class, e.g., `cat_01.jpg`, `dog_01.jpg`).")
    img_upload = st.file_uploader(
        "Upload ZIP or Multiple Images",
        type=["zip", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="img_up"
    )

    if img_upload:
        feats_list, reg_list, labels_list = [], [], []
        preview_imgs = []

        for file in img_upload:
            if file.name.endswith(".zip"):
                with zipfile.ZipFile(file, "r") as z:
                    for member in z.namelist():
                        if member.lower().endswith((".png", ".jpg", ".jpeg")) and not member.startswith("__MACOSX"):
                            parts = member.split("/")
                            label = parts[-2] if len(parts) > 1 else "default"
                            img = Image.open(io.BytesIO(z.read(member)))
                            f, b_val = extract_image_features(img)
                            feats_list.append(f)
                            reg_list.append(b_val)
                            labels_list.append(label)
                            if len(preview_imgs) < 4:
                                preview_imgs.append((img, label))
            else:
                label = file.name.split("_")[0] if "_" in file.name else "class_0"
                img = Image.open(file)
                f, b_val = extract_image_features(img)
                feats_list.append(f)
                reg_list.append(b_val)
                labels_list.append(label)
                if len(preview_imgs) < 4:
                    preview_imgs.append((img, label))

        if len(feats_list) >= 6 and len(set(labels_list)) >= 2:
            st.success(f"Extracted 32 visual features from {len(feats_list)} images across {len(set(labels_list))} classes.")
            p_cols = st.columns(len(preview_imgs))
            for idx, (p_img, p_lbl) in enumerate(preview_imgs):
                p_cols[idx].image(p_img, caption=f"Class: {p_lbl}", use_container_width=True)

            X_data = np.array(feats_list)
            y_reg_data = np.array(reg_list)
            le = LabelEncoder()
            y_clf_data = le.fit_transform(labels_list)
            feature_names = (
                ["R_mean", "G_mean", "B_mean", "R_std", "G_std", "B_std"]
                + [f"R_hist_{i}" for i in range(8)]
                + [f"G_hist_{i}" for i in range(8)]
                + [f"B_hist_{i}" for i in range(8)]
                + ["Grad_X", "Grad_Y"]
            )
            input_mode = "Image"
        else:
            st.warning("Please upload at least 6 images spanning at least 2 distinct classes.")

# ==========================================
# TAB 3: LIVE DATASET
# ==========================================
with tab3:
    st.subheader("Live Data Stream & Real-Time Prediction Simulator")
    col_l1, col_l2 = st.columns([1, 2])
    with col_l1:
        n_live = st.slider("Live Buffer Window Size (Samples)", 50, 300, 120)
        noise_lvl = st.slider("Live Sensor Noise Level", 0.1, 3.0, 0.8)
        stream_btn = st.button("Simulate New Live Data Batch")

    if "live_seed" not in st.session_state:
        st.session_state.live_seed = 100
    if stream_btn:
        st.session_state.live_seed += 1

    rng_live = np.random.default_rng(st.session_state.live_seed)
    t_steps = np.linspace(0, 10, n_live)
    s1 = np.sin(t_steps) * 10 + rng_live.normal(0, noise_lvl, n_live) + 25
    s2 = np.cos(t_steps) * 8 + rng_live.normal(0, noise_lvl, n_live) + 40
    s3 = (s1 * 0.4 + s2 * 0.3) + rng_live.normal(0, noise_lvl, n_live)
    live_reg = 1.8 * s1 + 1.2 * s2 - 0.9 * s3 + rng_live.normal(0, noise_lvl, n_live)
    live_clf = (live_reg > np.median(live_reg)).astype(int)

    live_df = pd.DataFrame({"Sensor_Alpha": s1, "Sensor_Beta": s2, "Sensor_Gamma": s3, "Target_Value": live_reg, "Alert_State": live_clf})

    with col_l2:
        st.line_chart(live_df[["Sensor_Alpha", "Sensor_Beta", "Sensor_Gamma"]])

    st.markdown("**Live Manual Probe (Real-Time Inference):**")
    sl1, sl2, sl3 = st.columns(3)
