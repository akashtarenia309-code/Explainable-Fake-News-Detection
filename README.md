# Explainable Fake News Detection

## Overview

This project builds and compares four text classifiers — Logistic Regression, Linear SVM, a BiLSTM, and a fine-tuned RoBERTa — to detect whether a news article is Fake or Real, using the ISOT Fake News Dataset. The goal was to build a reproducible NLP pipeline and compare how model complexity affects predictive performance and computational cost.

A Streamlit app is included that loads the final selected model (RoBERTa) and runs inference on user-submitted text.

**A note on "Explainable":** this project does not implement SHAP, LIME, Integrated Gradients, or attention-based token attribution. "Explainable" here refers to prediction confidence and decision context (which class, how confident, which model, what limitations) being transparently communicated to the user — not to feature-level explanations of which words drove a prediction. That's an honest limitation, not an oversight, and it's called out again below.

## Problem Statement

Given a news article's text, classify it as **Fake** or **Real**. The interesting part isn't the binary classification itself — modern models handle that well on this dataset — but understanding *how much* each modeling approach actually buys you in predictive performance, and at what computational cost, when moving from classical ML to deep learning to a transformer.

## Approach / Pipeline

```mermaid
flowchart LR
    A[Raw News Data] --> B[EDA]
    B --> C[Cleaning / Preprocessing]
    C --> D[Train/Test Split]
    D --> E[TF-IDF + Classical ML]
    D --> F[BiLSTM]
    D --> G[RoBERTa]
    E --> H[Final Comparison]
    F --> H
    G --> H
    H --> I[Streamlit Inference App]
```

## Dataset

ISOT Fake News Dataset. During EDA (Notebook 1), the Fake and Real subsets were found to carry a source-leakage signal: Real articles were disproportionately sourced from Reuters, often with a distinctive prefix pattern in the text. This is a known issue with this dataset and was treated as something to actively investigate and remediate (Notebook 2), rather than something to hide.

![Subject Distribution](images/subject_distribution.png)

## Project Workflow

| Notebook | Contents |
|---|---|
| `01_data_collection_and_eda.ipynb` | Data loading, EDA, duplicate/empty article analysis, Reuters leakage investigation |
| `02_nlp_preprocessing.ipynb` | Duplicate/empty removal, Reuters prefix removal, text cleaning, `clean_text` creation |
| `03_tfidf_feature_engineering.ipynb` | Reproducible 80/20 stratified train-test split (`random_state=42`), TF-IDF feature engineering |
| `04_classical_ml_models.ipynb` | Logistic Regression and Linear SVM baselines |
| `05_bilstm_model.ipynb` | BiLSTM deep learning baseline |
| `06_roberta_model.ipynb` | RoBERTa fine-tuning (GPU) |
| `07_final_comparison.ipynb` | Head-to-head comparison, error analysis, final model selection |

The final evaluation uses the same untouched test set of 7,718 samples established during the reproducible train/test split in Notebook 3. This allows the three final models to be compared directly on the same test data.

## Models Compared

- Logistic Regression and Linear SVM on TF-IDF features (unigrams + bigrams). Linear SVM was selected as the classical ML model for the final three-model comparison.
- **BiLSTM** — an embedding layer feeding a bidirectional LSTM, trained from scratch on the tokenized text.
- **RoBERTa** (`roberta-base`) — fine-tuned using the Hugging Face `Trainer` API.

## Results

All three model families were evaluated on the same untouched test set of 7,718 articles.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Train Time (s) | Predict Time (s) | Hardware |
|---|---|---|---|---|---|---|---|---|
| Classical ML (Linear SVM) | 0.9905 | 0.9871 | 0.9958 | 0.9914 | 0.9990 | N/A | 0.0125 | CPU |
| BiLSTM | 0.9909 | 0.9899 | 0.9936 | 0.9918 | 0.9990 | 751.21 | 41.13 | CPU |
| RoBERTa | 0.9962 | 0.9937 | 0.9995 | 0.9966 | 0.9999 | 10574.87 | 70.00 | NVIDIA RTX 2050 GPU |

![Predictive Performance Comparison](images/model_performance_comparison.png)

RoBERTa is the strongest model on every metric: F1 improves by 0.0052 over Classical ML and by 0.0048 over BiLSTM. Those numbers are worth stating plainly, and also worth putting in context — all three models already score above 0.99 F1 on this dataset. This is a near-ceiling performance setting, so the absolute gains from more sophisticated modeling are modest even though RoBERTa is unambiguously the best performer.

**On runtime:** Classical ML and BiLSTM were trained and evaluated on CPU; RoBERTa was trained and evaluated on an NVIDIA RTX 2050 GPU. The runtime figures above are observed experimental values from those specific runs, not a controlled, hardware-normalized benchmark. It would be incorrect to conclude from this table alone that RoBERTa is inherently slower — the comparison conflates model cost with hardware difference.

![Runtime Comparison](images/model_runtime_comparison.png)

## Error Analysis

![Confusion Matrix Comparison](images/model_confusion_matrices.png)

Total misclassifications out of 7,718 test samples:

- Classical ML: 73 errors
- BiLSTM: 70 errors
- RoBERTa: 29 errors

Using the label convention from Notebook 7 (0 = Fake, 1 = Real), a **false positive** is a Fake article predicted as Real, and a **false negative** is a Real article predicted as Fake. RoBERTa's 29 errors split into 27 false positives and 2 false negatives. Among its test-set errors, RoBERTa more often classified Fake articles as Real than Real articles as Fake.

![RoBERTa Confusion Matrix](images/roberta_confusion_matrix.png)

## Streamlit Application

`app.py` loads the already-trained RoBERTa model from `models/roberta_model/` and performs inference only — no training happens in the app. The model and tokenizer are cached using Streamlit's `@st.cache_resource` to avoid reloading the checkpoint on every app interaction. CUDA is used automatically when available, with a CPU fallback otherwise, and inference runs under `torch.no_grad()`.

The user pastes a news article or passage (minimum 20 words — the app is not designed for headlines or short snippets), clicks Predict, and the app returns:

- Predicted class (Fake / Real)
- Model confidence
- Fake and Real class probabilities
- Basic model details (model name, max sequence length, device used)

Run it locally with:

```bash
streamlit run app.py
```

The `models/roberta_model/` directory contains the fine-tuned weights (`model.safetensors`), config, and tokenizer files. The `.safetensors` file exceeds GitHub's normal file-size handling, so it is tracked via **Git LFS** in this repository — make sure `git lfs pull` has been run after cloning, or the model file will only be a pointer.

## Project Structure

```text
Explainable-Fake-News-Detection/
├── app.py
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_data_collection_and_eda.ipynb
│   ├── 02_nlp_preprocessing.ipynb
│   ├── 03_tfidf_feature_engineering.ipynb
│   ├── 04_classical_ml_models.ipynb
│   ├── 05_bilstm_model.ipynb
│   ├── 06_roberta_model.ipynb
│   └── 07_final_comparison.ipynb
├── models/
├── images/
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
└── data/
```

The `models/` directory contains the saved artifacts required for inference and reproducibility, including the fine-tuned RoBERTa model, tokenizer, classical ML artifacts, BiLSTM model, and final comparison results. Raw and processed datasets (`data/raw/`, `data/processed/`) are excluded from version control via `.gitignore`.

## Installation

```bash
cd Explainable-Fake-News-Detection
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- The ISOT dataset has known Reuters-style source patterns; while the explicit Reuters prefix was removed in preprocessing, residual stylistic or structural cues from the source distribution may still remain and could be influencing the models to some degree.
- Evaluation is based on a single static train/test split from one dataset. There is no cross-dataset or temporal validation.
- Generalization to news sources, topics, or time periods outside this dataset has not been tested.
- This is a text-pattern classifier, not a fact-checking system. It learned statistical regularities in how Fake and Real articles in this dataset are written — it does not verify claims against external sources.
- "Model confidence" reflects the model's own certainty in its prediction, not the probability that an article is objectively true or false. These are not the same thing, and the app is explicit about that distinction.

## Future Work

- Evaluate the trained models on an out-of-distribution news dataset to test generalization.
- Improve and better calibrate runtime/training-time reporting so comparisons across hardware are less ambiguous.
- Explore distillation of the RoBERTa model for cheaper, faster deployment.
- Optionally add formal interpretability (SHAP, LIME, or token-level attention analysis) in a future version — not currently implemented.

## Conclusion

RoBERTa is the best-performing model on this dataset by every predictive metric measured, and was selected as the model deployed in the Streamlit app. The margin over BiLSTM and the classical ML baseline is real but small, because all three models already perform close to ceiling on this dataset. The bigger takeaway from this project isn't which model "wins," but seeing concretely how much (or how little) each step up in model complexity actually buys you, and being honest about what runtime comparisons across CPU and GPU can and can't tell you.
