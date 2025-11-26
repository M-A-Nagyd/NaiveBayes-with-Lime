import streamlit as st
import pandas as pd
import numpy as np
import chardet
import matplotlib.pyplot as plt
import seaborn as sns
import re
import html
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder
from lime.lime_text import LimeTextExplainer
from wordcloud import WordCloud
from scipy import sparse

plt.switch_backend("Agg")


# -------------------------------------------------------------------
# Streamlit Config
# -------------------------------------------------------------------
st.set_page_config(page_title="Naive Bayes + LIME", layout="wide")
st.title("LIME Explainable Naive Bayes — Custom vs Sklearn")


# -------------------------------------------------------------------
# Custom Hardcoded MultinomialNB
# -------------------------------------------------------------------
class HardcodedMultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if sparse.issparse(X):
            X = X.tocsr()

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        class_count = np.zeros(n_classes)
        feature_count = np.zeros((n_classes, n_features))

        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            class_count[i] = X_c.shape[0]
            feature_count[i] = np.asarray(X_c.sum(axis=0)).ravel()

        smoothed_fc = feature_count + self.alpha
        smoothed_cc = smoothed_fc.sum(axis=1).reshape(-1, 1)

        self.feature_log_prob_ = np.log(smoothed_fc) - np.log(smoothed_cc)

        eps = 1e-12
        safe_count = class_count + eps
        self.class_log_prior_ = np.log(safe_count) - np.log(safe_count.sum())

        return self

    def _joint_log_likelihood(self, X):
        if sparse.issparse(X):
            jll = X.dot(self.feature_log_prob_.T)
        else:
            jll = np.dot(X, self.feature_log_prob_.T)
        return np.asarray(jll) + self.class_log_prior_

    def predict(self, X):
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        log_prob = jll - jll.max(axis=1, keepdims=True)
        prob = np.exp(log_prob)
        return prob / prob.sum(axis=1, keepdims=True)


# -------------------------------------------------------------------
# Split Classification Report into Tables
# -------------------------------------------------------------------
def split_classification_report(y_true, y_pred, class_names):
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    df_class = pd.DataFrame(report).transpose()
    df_class = df_class.loc[class_names][["precision", "recall", "f1-score", "support"]]
    df_class = df_class.round(3)
    df_class["support"] = df_class["support"].astype(int)

    df_accuracy = pd.DataFrame({"Accuracy": [round(report["accuracy"], 3)]})

    df_macro = pd.DataFrame({
        "precision": [round(report["macro avg"]["precision"], 3)],
        "recall": [round(report["macro avg"]["recall"], 3)],
        "f1-score": [round(report["macro avg"]["f1-score"], 3)],
    })

    df_weighted = pd.DataFrame({
        "precision": [round(report["weighted avg"]["precision"], 3)],
        "recall": [round(report["weighted avg"]["recall"], 3)],
        "f1-score": [round(report["weighted avg"]["f1-score"], 3)],
    })

    return df_class, df_accuracy, df_macro, df_weighted


# -------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, model_name, class_names):
    fig, ax = plt.subplots(figsize=(5, 4))
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    sns.heatmap(cm, annot=True, cmap="Purples", fmt="d", ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig)
    plt.close(fig)


def generate_wordcloud(text_data, title):
    text = " ".join(pd.Series(text_data).astype(str))
    if not text.strip():
        st.info("No text found for WordCloud.")
        return

    wc = WordCloud(width=800, height=400, background_color="white").generate(text)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    st.pyplot(fig)
    plt.close(fig)


def robust_highlight(text, lime_features):
    weights = {w.lower(): s for w, s in lime_features}
    parts = re.findall(r"\w+|\W+", text)
    output = []

    for p in parts:
        if re.match(r"\w+", p):
            score = weights.get(p.lower(), 0.0)
            if score != 0.0:
                color = "palegreen" if score > 0 else "salmon"
                output.append(f"<mark style='background-color:{color};padding:2px'>{html.escape(p)}</mark>")
            else:
                output.append(html.escape(p))
        else:
            output.append(html.escape(p))

    return "".join(output)


# -------------------------------------------------------------------
# Model Page Renderer (FULLY FIXED)
# -------------------------------------------------------------------
def render_model_page(model_key, title):
    if not st.session_state.get("trained", False):
        st.info("Upload data and train first.")
        return

    st.header(title)
    accuracy = st.session_state[f"accuracy_{model_key}"]
    st.success(f"Accuracy: {accuracy*100:.2f}%")

    y_test = st.session_state.y_test
    y_pred = st.session_state[f"y_pred_{model_key}"]
    class_names = st.session_state.class_names

    # ---------------- Classification Report Split ----------------
    st.subheader("📊 Classification Report")

    df_class, df_acc, df_macro, df_weighted = split_classification_report(
        y_test, y_pred, class_names
    )

    st.markdown("### ▶ Class-wise Metrics")
    st.dataframe(df_class)

    st.markdown("### ▶ Overall Accuracy")
    st.dataframe(df_acc)

    st.markdown("### ▶ Macro Average")
    st.dataframe(df_macro)

    st.markdown("### ▶ Weighted Average")
    st.dataframe(df_weighted)

    # ---------------- Confusion Matrix ----------------
    plot_confusion_matrix(y_test, y_pred, title, class_names)

    # ---------------- WordCloud ----------------
    with st.expander("WordCloud — Training Text", expanded=True):
        generate_wordcloud(st.session_state.X_train_text, "Training Text WordCloud")

    # ---------------- LIME Explainability ----------------
    st.subheader("LIME Explainability")

    X_test_text = st.session_state.X_test_text
    index = st.number_input("Choose Test Index", 0, len(X_test_text)-1, 0)
    num_features = st.slider("Number of LIME Features", 5, 20, 8)

    sample = X_test_text.iloc[index]
    model = st.session_state[f"model_{model_key}"]
    vectorizer = st.session_state[f"vectorizer_{model_key}"]

    explainer = LimeTextExplainer(class_names=class_names)

    def predict_fn(texts):
        return model.predict_proba(vectorizer.transform(texts))

    explanation = explainer.explain_instance(sample, predict_fn, num_features=num_features)

    pred_label = int(model.predict(vectorizer.transform([sample]))[0])

    # FIX: ensure valid LIME label
    if pred_label not in explanation.local_exp:
        pred_label = list(explanation.local_exp.keys())[0]

    st.info(f"Prediction: {class_names[pred_label]} | Actual: {class_names[int(y_test[index])]}")

    # Probability table
    probs = model.predict_proba(vectorizer.transform([sample]))[0]
    prob_df = pd.DataFrame({
        "Class": class_names,
        "Probability": probs
    }).sort_values("Probability", ascending=False)
    st.table(prob_df.style.format({"Probability": "{:.2%}"}))

    # Highlighted text
    st.subheader("Highlighted Text")
    lime_features = explanation.as_list(label=pred_label)
    st.markdown(robust_highlight(sample, lime_features), unsafe_allow_html=True)

    # LIME Plot
    fig = explanation.as_pyplot_figure(label=pred_label)
    st.pyplot(fig)
    plt.close(fig)


# -------------------------------------------------------------------
# Compare Page
# -------------------------------------------------------------------
def render_compare_page():
    if not st.session_state.get("trained", False):
        st.info("Train the models first.")
        return

    st.header("Compare Models")

    acc_c = st.session_state["accuracy_custom"]
    acc_s = st.session_state["accuracy_sk"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Custom NB", "Sklearn NB"], [acc_c, acc_s], color=["purple", "green"])
    for i, v in enumerate([acc_c, acc_s]):
        ax.text(i, v + 0.02, f"{v*100:.2f}%", ha="center")
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    plt.close(fig)


# -------------------------------------------------------------------
# Sidebar: Upload & Train
# -------------------------------------------------------------------
st.sidebar.header("Train Models")
uploaded = st.sidebar.file_uploader("Upload CSV File", type=["csv"])

if uploaded:
    raw = uploaded.read()
    encoding = chardet.detect(raw)["encoding"] or "utf-8"
    df = pd.read_csv(pd.io.common.BytesIO(raw), encoding=encoding)

    st.write("### Dataset Preview")
    st.dataframe(df.head())

    target_col = st.sidebar.selectbox("Target Column", df.columns)
    text_col = st.sidebar.selectbox("Text column", [c for c in df.columns if c != target_col])
    test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.2)

    if st.sidebar.button("Train"):
        X = df[text_col].astype(str)
        le = LabelEncoder()
        y = le.fit_transform(df[target_col])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Custom NB
        vec_c = TfidfVectorizer(max_features=2000, stop_words="english")
        tr_c = vec_c.fit_transform(X_train)
        te_c = vec_c.transform(X_test)
        m_c = HardcodedMultinomialNB().fit(tr_c, y_train)
        pred_c = m_c.predict(te_c)
        acc_c = accuracy_score(y_test, pred_c)

        # Sklearn NB
        vec_s = CountVectorizer(max_features=2000, stop_words="english", ngram_range=(1, 2))
        tr_s = vec_s.fit_transform(X_train)
        te_s = vec_s.transform(X_test)
        m_s = MultinomialNB().fit(tr_s, y_train)
        pred_s = m_s.predict(te_s)
        acc_s = accuracy_score(y_test, pred_s)

        st.session_state.trained = True
        st.session_state.class_names = le.classes_.tolist()
        st.session_state.X_train_text = X_train
        st.session_state.X_test_text = X_test.reset_index(drop=True)
        st.session_state.y_test = y_test

        st.session_state.model_custom = m_c
        st.session_state.vectorizer_custom = vec_c
        st.session_state.y_pred_custom = pred_c
        st.session_state.accuracy_custom = acc_c

        st.session_state.model_sk = m_s
        st.session_state.vectorizer_sk = vec_s
        st.session_state.y_pred_sk = pred_s
        st.session_state.accuracy_sk = acc_s

        st.sidebar.success("Training completed!")


# -------------------------------------------------------------------
# Navigation
# -------------------------------------------------------------------
page = st.sidebar.radio("View Page", ["Custom Model", "Sklearn Model", "Compare"])

if page == "Custom Model":
    render_model_page("custom", "Custom Hardcoded MultinomialNB (TF-IDF)")

elif page == "Sklearn Model":
    render_model_page("sk", "Sklearn MultinomialNB ")

else:
    render_compare_page()
