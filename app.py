from io import BytesIO
from pathlib import Path
import re
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)

st.set_page_config(page_title="ML Models GUI", layout="centered")

st.markdown(
    """
    <style>
        .stApp {
            background-color: #F0F0FD;
            color: #060606;
        }
        [data-testid="stSidebar"] {
            background-color: #016030;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span:not([data-baseweb="tag"] span) {
            color: #F0F0FD;
        }

        /* Top header bar */
        header[data-testid="stHeader"],
        .stAppHeader {
            background-color: #F0F0FD !important;
            border-bottom: 1px solid #c5cad6 !important;
        }
        header[data-testid="stHeader"] *,
        .stAppHeader * {
            color: #016030 !important;
        }

        /* Bordered model cards & panels */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border: 1px solid #c5cad6 !important;
            border-radius: 10px !important;
        }

        /* Secondary & navigation buttons */
        .stButton > button:not([kind="primary"]) {
            background-color: #ffffff;
            color: #060606;
            border: 1px solid #c5cad6;
            border-radius: 6px;
            font-weight: 600;
        }
        .stButton > button:not([kind="primary"]):hover {
            background-color: #e6e7f7;
            border-color: #016030;
            color: #016030;
        }

        /* Primary Predict button */
        .stButton > button[kind="primary"] {
            background-color: #016030;
            border-color: #016030;
            color: #F0F0FD;
            font-weight: 700;
            border-radius: 6px;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #014824;
            border-color: #014824;
            color: #F0F0FD;
        }

        /* Text area (Arabic news input) */
        [data-testid="stTextArea"] textarea {
            background-color: #ffffff !important;
            color: #060606 !important;
            border: 1px solid #c5cad6 !important;
            border-radius: 8px !important;
        }
        [data-testid="stTextArea"] textarea:focus {
            border-color: #016030 !important;
        }

        /* Dark numeric input fields */
        [data-testid="stNumberInput"] > div > div {
            background-color: #101820 !important;
            border: 1px solid #2b3a4a !important;
            border-radius: 6px !important;
        }
        [data-testid="stNumberInput"] input {
            background-color: transparent !important;
            color: #F0F0FD !important;
            font-weight: 600;
        }
        [data-testid="stNumberInput"] button {
            background-color: transparent !important;
            color: #c5cad6 !important;
            border: none !important;
        }

        /* File uploader dropzone (Image model view) */
        [data-testid="stFileUploader"] section {
            background-color: #ffffff !important;
            border: 1px dashed #016030 !important;
            border-radius: 8px !important;
        }
        [data-testid="stFileUploader"] section > div,
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span {
            color: #060606 !important;
        }
        [data-testid="stFileUploader"] button {
            background-color: #016030 !important;
            color: #F0F0FD !important;
            border-color: #016030 !important;
            font-weight: 600 !important;
        }

        /* Metrics */
        [data-testid="stMetricLabel"] *,
        [data-testid="stMetricValue"] * {
            color: #060606 !important;
        }

        /* Center main content and cap width on wide screens */
        .block-container {
            max-width: 960px !important;
            margin: 0 auto !important;
            padding-top: 6rem !important;
            padding-bottom: 2rem !important;
        }

        /* Keep bordered cards consistent and slightly tighter */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #ffffff;
            border: 1px solid #c5cad6 !important;
            border-radius: 10px !important;
            padding: 0.35rem 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
TEXT_ARTIFACTS_DIR = BASE_DIR / "text model" / "models"
REG_MODEL_PATH = BASE_DIR / "regression model" / "models" / "regression_model.joblib"
IMAGE_DIR = BASE_DIR / "Image model" / "part B"
IMAGE_MODELS_DIR = IMAGE_DIR / "models"
IMAGE_FEATURES_PATH = IMAGE_DIR / "outputs" / "features.npz"

# features.py lives next to the image models: the app needs it to preprocess uploads,
# and joblib needs it to load the KNN / ensemble pipelines.
sys.path.insert(0, str(IMAGE_DIR))

IMAGE_MODEL_FILES = {
    "Stacking (LR + KNN)": "ensemble_stacking_pipeline.joblib",
    "Voting (LR + KNN)": "ensemble_voting_pipeline.joblib",
    "Logistic Regression": "logreg_pipeline.joblib",
    "KNN": "knn_pipeline.joblib",
    "K-Means": "kmeans_model.joblib",
}

HTML_RE = re.compile(r"<[^>]+>")
TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670]")
HAMZA_ALEF_RE = re.compile(r"[أإآ]")
YA2_RE = re.compile(r"[يى]")
DIGITS_RE = re.compile(r"[0-9٠-٩]+")
PUNCT_RE = re.compile(r"[،؛؟«»“”\"'’.,!?:;()\[\]{}<>/\\|@#$%^&*~`+=_—–\-ـ]")
WHITESPACE_RE = re.compile(r"\s+")

ARABIC_STOPWORDS = {
    "في", "من", "الي", "علي", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "اللواتي", "هو", "هي", "هم", "هن", "نحن",
    "انا", "انت", "انتم", "كان", "كانت", "كانوا", "يكون", "تكون", "ان",
    "انها", "انه", "انهم", "لا", "لم", "لن", "ما", "ماذا", "متي", "اين",
    "كيف", "لماذا", "كل", "بعض", "غير", "بين", "حتي", "منذ", "خلال",
    "حول", "ضد", "نحو", "فوق", "تحت", "امام", "خلف", "بعد", "قبل", "عند",
    "لدى", "لدي", "او", "ام", "ثم", "بل", "لكن", "كما", "اذا", "لو", "قد",
    "لقد", "سوف", "ايضا", "فقط", "جدا", "اكثر", "اقل", "اول", "ثاني", "به",
    "بها", "بهم", "له", "لها", "لهم", "فيه", "فيها", "فيهم", "منه", "منها",
    "منهم", "عليه", "عليها", "عليهم", "اليه", "اليها", "اليهم", "و",
}

if "active_view" not in st.session_state:
    st.session_state.active_view = "Home"


def set_view(view_name: str) -> None:
    st.session_state.active_view = view_name


def clean_arabic_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = HTML_RE.sub(" ", text)
    text = TASHKEEL_RE.sub("", text)
    text = text.lower()
    text = HAMZA_ALEF_RE.sub("ا", text)
    text = YA2_RE.sub("ي", text)
    text = DIGITS_RE.sub(" ", text)
    text = PUNCT_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    tokens = [tok for tok in text.split() if tok not in ARABIC_STOPWORDS]
    return " ".join(tokens)


@st.cache_resource
def load_text_artifacts(artifacts_dir: Path):
    vec_path = artifacts_dir / "tfidf_vectorizer.joblib"
    svm_path = artifacts_dir / "linear_svc_model.joblib"
    lr_path = artifacts_dir / "logreg_model.joblib"
    analytics_path = artifacts_dir / "text_analytics.joblib"
    cm_plot_path = artifacts_dir / "text_confusion_matrices.png"

    models_ready = vec_path.exists() and svm_path.exists() and lr_path.exists()
    models = (
        (joblib.load(vec_path), joblib.load(svm_path), joblib.load(lr_path))
        if models_ready
        else None
    )
    analytics = joblib.load(analytics_path) if analytics_path.exists() else None
    plot_path = cm_plot_path if cm_plot_path.exists() else None

    return {
        "models": models,
        "analytics": analytics,
        "plot_path": plot_path,
    }


def render_text_view() -> None:
    render_back_button()
    st.header("Text Model : Arabic News Classification")
    st.write("Predict the label of a news article")

    if "show_text_analytics" not in st.session_state:
        st.session_state.show_text_analytics = False

    # Always visible button outside any conditional block
    if st.button("Model Analytics"):
        st.session_state.show_text_analytics = not st.session_state.show_text_analytics

    bundle = load_text_artifacts(TEXT_ARTIFACTS_DIR)
    models = bundle["models"]

    if models is None:
        st.warning(f"Missing saved text artifacts in: `{TEXT_ARTIFACTS_DIR}`")
    else:
        vectorizer, svm_model, lr_model = models
        raw_text = st.text_area("Enter Arabic news article below", height=160)

        if st.button("Predict", type="primary"):
            if not raw_text.strip():
                st.error("Please enter some text first.")
            else:
                cleaned = clean_arabic_text(raw_text)
                features = vectorizer.transform([cleaned])

                svm_pred = svm_model.predict(features)[0]
                lr_pred = lr_model.predict(features)[0]

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("LinearSVC")
                    st.success(f"Predicted: **{svm_pred}**")
                with col2:
                    st.subheader("LogisticRegression")
                    st.success(f"Predicted: **{lr_pred}**")
                    if hasattr(lr_model, "predict_proba"):
                        probs = lr_model.predict_proba(features)[0]
                        ranked = sorted(
                            zip(lr_model.classes_, probs),
                            key=lambda item: item[1],
                            reverse=True,
                        )
                        top_label, top_prob = ranked[0]
                        if top_prob < 0.50 and len(ranked) >= 2:
                            second_label, second_prob = ranked[1]
                            st.caption(
                                f"Low confidence (<50%) — Top 2: "
                                f"**{top_label}** ({top_prob:.2%}), "
                                f"**{second_label}** ({second_prob:.2%})"
                            )
                        else:
                            st.caption(f"Top probability: {top_label} ({top_prob:.2%})")

    if st.session_state.show_text_analytics:
        st.divider()
        st.subheader("Model Analytics")

        analytics = bundle["analytics"]
        plot_path = bundle["plot_path"]

        if analytics is None:
            st.warning(f"Analytics file not found in `{TEXT_ARTIFACTS_DIR}` (`text_analytics.joblib`).")
        else:
            info = analytics.get("dataset_info", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Deduped Articles", f"{info.get('total_deduped_rows', 0):,}")
            m2.metric("TF-IDF Features", f"{info.get('vocab_size', 0):,}")
            m3.metric("Best LogReg C", str(info.get("best_lr_c", "-")))
            m4.metric("Best LinearSVC C", str(info.get("best_svm_c", "-")))

            st.markdown("**Held-Out Test Summary**")
            st.dataframe(analytics["test_summary"], use_container_width=True)

            st.markdown("**Validation `C` Tuning Results**")
            st.dataframe(analytics["val_tuning"], use_container_width=True)

            selected_rep_model = st.selectbox(
                "Classification Report Model",
                options=list(analytics["reports"].keys()),
            )
            st.dataframe(analytics["reports"][selected_rep_model], use_container_width=True)

            st.markdown("**Labeled Confusion Matrices**")
            # for model_name, cm_df in analytics["confusion_matrices"].items():
            #     st.caption(model_name)
            #     st.dataframe(cm_df, use_container_width=True)

        if plot_path is not None:
            st.image(str(plot_path), use_container_width=True)


@st.cache_resource
def load_regression_model(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def render_back_button() -> None:
    st.button("← Back to Home", on_click=set_view, args=("Home",))


def render_home() -> None:
    st.title("ML Prediction Project")
    st.write("Choose a model to test predictions:")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.button("Image", use_container_width=True, on_click=set_view, args=("Image",))
    with col2:
        st.button("Text", use_container_width=True, on_click=set_view, args=("Text",))
    with col3:
        st.button("Numerical", use_container_width=True, on_click=set_view, args=("Numerical",))



REG_MODELS_DIR = BASE_DIR / "regression model" / "models"


REG_MODELS_DIR = BASE_DIR / "regression model" / "models"


@st.cache_resource
def load_regression_bundle(models_dir: Path):
    lin_path = models_dir / "lin_reg_log.joblib"
    knn_path = models_dir / "knn_k3.joblib"
    cols_path = models_dir / "reg_feature_cols.joblib"
    analytics_path = models_dir / "reg_analytics.joblib"
    plot_path = models_dir / "reg_test_comparison.png"

    if not (lin_path.exists() and knn_path.exists()):
        return None

    return {
        "lin_model": joblib.load(lin_path),
        "knn_model": joblib.load(knn_path),
        "feature_cols": joblib.load(cols_path) if cols_path.exists() else None,
        "analytics": joblib.load(analytics_path) if analytics_path.exists() else None,
        "plot_path": plot_path if plot_path.exists() else None,
    }


def render_numerical_view() -> None:
    render_back_button()
    st.header("Numerical Model — Player Value Prediction")
    st.write("Predict a player's market value (`€`) from key attributes")

    if "show_reg_analytics" not in st.session_state:
        st.session_state.show_reg_analytics = False



    bundle = load_regression_bundle(REG_MODELS_DIR)
    if bundle is None:
        st.warning(f"Missing `lin_reg_log.joblib` or `knn_k3.joblib` in: `{REG_MODELS_DIR}`")
    else:
        lin_model = bundle["lin_model"]
        knn_model = bundle["knn_model"]
        feature_cols = bundle["feature_cols"]

        model_choice = st.selectbox(
            "Model",
            options=["Linear Regression (log target)", "KNN Regression (K=3, raw target)"],
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=15, max_value=50, value=24, step=1)
            ova = st.number_input("OVA", min_value=40.0, max_value=99.0, value=75.0, step=1.0)
            pot = st.number_input("POT", min_value=40.0, max_value=99.0, value=78.0, step=1.0)
        with col2:
            height_cm = st.number_input("Height_cm", min_value=140.0, max_value=220.0, value=180.0, step=1.0)
            weight_kg = st.number_input("Weight_kg", min_value=45.0, max_value=130.0, value=75.0, step=1.0)
            hits_num = st.number_input("Hits_num", min_value=0.0, max_value=1_000_000.0, value=10.0, step=1.0)
        with col3:
            wf = st.number_input("W/F", min_value=1, max_value=5, value=3, step=1)
            sm = st.number_input("SM", min_value=1, max_value=5, value=3, step=1)
            ir = st.number_input("IR", min_value=1, max_value=5, value=1, step=1)

        col4, col5 = st.columns(2)
        with col4:
            best_pos = st.selectbox(
                "Best Position",
                options=[
                    "ST", "CF", "LW", "RW", "LF", "RF",
                    "CAM", "CM", "CDM", "LM", "RM",
                    "CB", "LB", "RB", "LWB", "RWB",
                    "GK",
                ],
            )
            preferred_foot = st.selectbox("Preferred Foot", options=["Right", "Left"])
        with col5:
            aw = st.selectbox("A/W", options=["High", "Medium", "Low"])
            dw = st.selectbox("D/W", options=["High", "Medium", "Low"])

        if st.button("Predict", type="primary"):
            row = {
                "Age": age,
                "OVA": ova,
                "POT": pot,
                "Height_cm": height_cm,
                "Weight_kg": weight_kg,
                "Hits_num": hits_num,
                "W/F": wf,
                "SM": sm,
                "IR": ir,
                "Best Position": best_pos,
                "Preferred Foot": preferred_foot,
                "A/W": aw,
                "D/W": dw,
            }
            if feature_cols:
                input_df = pd.DataFrame([{c: row.get(c, np.nan) for c in feature_cols}])
            else:
                input_df = pd.DataFrame([row])

            if model_choice.startswith("Linear"):
                pred_eur = float(np.clip(np.expm1(lin_model.predict(input_df)[0]), 0.0, None))
            else:
                pred_eur = float(np.clip(knn_model.predict(input_df)[0], 0.0, None))

            st.success(f"Predicted Value: **€{pred_eur:,.2f}**")
    # Always visible button row outside any conditional block
    if st.button("Model Analytics"):
        st.session_state.show_reg_analytics = not st.session_state.show_reg_analytics

    if st.session_state.show_reg_analytics and bundle is not None:
        st.divider()
        st.subheader("Model Analytics")

        analytics = bundle["analytics"]
        plot_path = bundle["plot_path"]

        if analytics is None:
            st.warning("`reg_analytics.joblib` was not loaded.")
        else:
            if "final_cv_summary" in analytics:
                st.markdown("**Final Cross-Validation Summary**")
                st.dataframe(analytics["final_cv_summary"], use_container_width=True)
            if "results" in analytics:
                st.markdown("**Test Set Results**")
                st.dataframe(analytics["results"], use_container_width=True)

        if plot_path is not None:
            st.image(str(plot_path), use_container_width=True)

@st.cache_resource
def load_regression_analytics(models_dir: Path):
    analytics_path = models_dir / "reg_analytics.joblib"
    plot_path = models_dir / "reg_test_comparison.png"
    data = joblib.load(analytics_path) if analytics_path.exists() else None
    return data, (plot_path if plot_path.exists() else None)

@st.cache_resource
def load_image_bundle(models_dir: Path):
    import features  # noqa: F401  (must be importable before unpickling)

    models = {
        name: joblib.load(models_dir / filename)
        for name, filename in IMAGE_MODEL_FILES.items()
        if (models_dir / filename).exists()
    }
    scaler_path = models_dir / "scaler.joblib"
    pca_path = models_dir / "pca.joblib"

    # K-Means was saved without the scaler and PCA, so it needs them separately.
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    pca = joblib.load(pca_path) if pca_path.exists() else None
    if scaler is None or pca is None:
        models.pop("K-Means", None)

    return {"models": models, "scaler": scaler, "pca": pca}


def predict_kmeans(saved: dict, X_pca: np.ndarray) -> np.ndarray:
    """Assign clusters to PCA features, then map each cluster to its class name."""
    X = X_pca[:, : saved["n_components"]].astype(np.float64)
    clusters = saved["kmeans"].predict(X)
    return np.array([saved["cluster_to_label"][c] for c in clusters])


@st.cache_data
def load_image_analytics(features_path: Path, models_dir: Path):
    """Evaluate every saved image model on the test set stored by notebook 01."""
    if not features_path.exists():
        return None

    data = np.load(features_path)
    X_test, y_test = data["X_test_p"].astype(np.float64), data["y_test"]
    classes = [str(c) for c in data["classes"]]

    summary, reports, matrices = [], {}, {}
    for name, model in load_image_bundle(models_dir)["models"].items():
        if name == "K-Means":
            y_pred = predict_kmeans(model, X_test)
        else:
            # features.npz is already scaled and PCA-reduced: skip those two steps
            y_pred = model[2:].predict(X_test)

        report = classification_report(
            y_test, y_pred, labels=classes, output_dict=True, zero_division=0
        )
        summary.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Macro F1": report["macro avg"]["f1-score"],
            }
        )
        reports[name] = pd.DataFrame(report).T
        matrices[name] = confusion_matrix(y_test, y_pred, labels=classes)

    return {
        "test_summary": pd.DataFrame(summary),
        "reports": reports,
        "confusion_matrices": matrices,
        "classes": classes,
        "n_test": len(y_test),
        "n_features": X_test.shape[1],
    }


def render_image_prediction(bundle: dict) -> None:
    models = bundle["models"]
    model_choice = st.selectbox("Model", options=list(models.keys()), key="image_model_choice")
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        try:
            st.image(Image.open(BytesIO(uploaded.getvalue())), width=300)
        except OSError:
            st.error("This file could not be read as an image.")
            return

    if not st.button("Predict", type="primary"):
        return
    if uploaded is None:
        st.error("Please upload an image first.")
        return

    import features

    x = features.features_from_file(BytesIO(uploaded.getvalue()))
    model = models[model_choice]

    if model_choice == "K-Means":
        x_pca = bundle["pca"].transform(bundle["scaler"].transform(x))
        st.success(f"Predicted: **{predict_kmeans(model, x_pca)[0]}**")
        missing = sorted(set(model["classes"]) - set(model["cluster_to_label"].values()))
        note = "K-Means is unsupervised, so it gives no probability."
        if missing:
            note += f" No cluster maps to: {', '.join(missing)}."
        st.caption(note)
        return

    probs = model.predict_proba(x)[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda item: item[1], reverse=True)
    st.success(f"Predicted: **{model.predict(x)[0]}**")
    top_label, top_prob = ranked[0]
    if top_prob < 0.50:
        second_label, second_prob = ranked[1]
        st.caption(
            f"Low confidence (<50%) — Top 2: "
            f"**{top_label}** ({top_prob:.2%}), "
            f"**{second_label}** ({second_prob:.2%})"
        )
    else:
        st.caption(f"Top probability: {top_label} ({top_prob:.2%})")
    st.dataframe(
        pd.DataFrame(ranked, columns=["Class", "Probability"]),
        use_container_width=True,
        hide_index=True,
    )


def render_image_analytics() -> None:
    st.divider()
    st.subheader("Model Analytics")

    analytics = load_image_analytics(IMAGE_FEATURES_PATH, IMAGE_MODELS_DIR)
    if analytics is None:
        st.warning(f"Test features not found: `{IMAGE_FEATURES_PATH}`")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Test Images", f"{analytics['n_test']:,}")
    m2.metric("PCA Features", f"{analytics['n_features']:,}")
    m3.metric("Classes", len(analytics["classes"]))

    st.markdown("**Held-Out Test Summary**")
    st.dataframe(analytics["test_summary"], use_container_width=True, hide_index=True)

    selected = st.selectbox(
        "Classification Report Model",
        options=list(analytics["reports"].keys()),
        key="image_report_model",
    )
    st.dataframe(analytics["reports"][selected], use_container_width=True)

    st.markdown("**Confusion Matrix**")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        analytics["confusion_matrices"][selected], display_labels=analytics["classes"]
    ).plot(ax=ax, cmap="Greens", colorbar=False)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_image_view() -> None:
    render_back_button()
    st.header("Image Model : Scene Classification")
    st.write("Predict the scene in a photo: buildings, forest, mountain, sea or street")

    if "show_image_analytics" not in st.session_state:
        st.session_state.show_image_analytics = False

    if st.button("Model Analytics", key="image_analytics_button"):
        st.session_state.show_image_analytics = not st.session_state.show_image_analytics

    bundle = load_image_bundle(IMAGE_MODELS_DIR) if IMAGE_DIR.joinpath("features.py").exists() else None

    if bundle is None or not bundle["models"]:
        st.warning(f"Missing `features.py` or saved image models in: `{IMAGE_DIR}`")
        return

    render_image_prediction(bundle)

    if st.session_state.show_image_analytics:
        render_image_analytics()


view = st.session_state.active_view
if view == "Home":
    render_home()
elif view == "Text":
    render_text_view()
elif view == "Numerical":
    render_numerical_view()
elif view == "Image":
    render_image_view()