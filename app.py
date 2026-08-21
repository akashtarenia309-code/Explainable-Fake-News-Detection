# app.py
# Explainable Fake News Detection — Streamlit inference app for the fine-tuned RoBERTa model.

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # local Anaconda OpenMP duplicate-runtime workaround — must run before torch import

import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/roberta_model"
MAX_LENGTH = 256
MIN_WORDS = 20
LABEL_MAP = {0: "Fake", 1: "Real"}


@st.cache_resource
def load_model():
    """Load the fine-tuned RoBERTa tokenizer/model once per session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict(text, tokenizer, model, device):
    """Run one forward pass and return the predicted label, confidence, and full probability vector."""
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]
    predicted_class = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_class].item()

    return predicted_class, confidence, probabilities


# ---------- Page setup ----------
st.set_page_config(page_title="Explainable Fake News Detection", layout="centered")

st.title("Explainable Fake News Detection")
st.write(
    "This app uses a RoBERTa transformer fine-tuned to classify news articles as **Fake** or **Real** "
    "based on writing patterns learned from a labeled news dataset. Paste a complete article or passage below."
)

# ---------- Load model ----------
try:
    tokenizer, model, device = load_model()
except OSError:
    st.error(
        f"Could not load the model from '{MODEL_PATH}'. Make sure the trained RoBERTa model files "
        "are present in that folder before running this app."
    )
    st.stop()

# ---------- Text input ----------
article_text = st.text_area(
    "Paste a news article",
    height=250,
    placeholder="Paste a complete news article or news passage here (not just a headline)..."
)

word_count = len(article_text.split())
st.caption(f"Word count: {word_count}")

predict_clicked = st.button("Predict")

# ---------- Prediction ----------
if predict_clicked:
    if word_count == 0:
        st.warning("Please paste a news article before predicting.")
    elif word_count < MIN_WORDS:
        st.warning(
            f"This application is designed for complete news articles or passages, not short snippets. "
            f"Please enter at least {MIN_WORDS} words (currently {word_count})."
        )
    else:
        try:
            predicted_class, confidence, probabilities = predict(article_text, tokenizer, model, device)
            label = LABEL_MAP[predicted_class]
            fake_probability = probabilities[0].item()
            real_probability = probabilities[1].item()

            if label == "Real":
                st.success(f"Prediction: {label}")
            else:
                st.error(f"Prediction: {label}")

            st.info(f"Model confidence: {confidence * 100:.2f}%")

            # ---------- Explanation section ----------
            with st.expander("Explanation / details"):
                st.write(f"**Predicted class:** {label}")
                st.write(f"**Model confidence:** {confidence * 100:.2f}%")
                st.write(f"**Fake probability:** {fake_probability:.2%}")
                st.write(f"**Real probability:** {real_probability:.2%}")
                st.write(f"**Word count:** {word_count}")
                st.write("**Model used:** RoBERTa (roberta-base, fine-tuned)")
                st.write(f"**Maximum sequence length:** {MAX_LENGTH} tokens")
                st.write(f"**Device used:** {device}")
                st.write(
                    "This prediction reflects patterns the model learned from its training data "
                    "(word choice, phrasing, and structural style), not a fact-checking verdict. "
                    "It is not a definitive assessment of factual accuracy and should not be used "
                    "as the sole basis for judging an article's truthfulness."
                )
        except RuntimeError as e:
            st.error(f"Prediction failed: {e}")

st.caption(
    "Disclaimer: this tool classifies text based on patterns learned during training. "
    "It is not a fact-checking system and its output should not be treated as a definitive truth judgment."
)