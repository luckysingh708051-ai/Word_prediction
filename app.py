import os
import pickle
import string
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_CANDIDATES = ["lstm_model.h5", "lstm_model .h5", "lstm_model (1).h5", "lstm_model.keras"]
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")
MAX_LEN_PATH = os.path.join(BASE_DIR, "max_len.pkl")

st.set_page_config(
    page_title="Next Word Prediction — LSTM",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-aware styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .hero-card {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(16, 185, 129, 0.10));
        border: 1px solid rgba(99, 102, 241, 0.25);
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.82;
        margin: 0;
    }
    .prediction-banner {
        padding: 1.15rem 1.35rem;
        border-radius: 14px;
        background: rgba(99, 102, 241, 0.10);
        border: 1px solid rgba(99, 102, 241, 0.30);
        margin: 0.6rem 0 1rem 0;
    }
    .prediction-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.75;
        margin-bottom: 0.2rem;
    }
    .prediction-word {
        font-size: 2rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .prediction-conf {
        font-size: 0.9rem;
        opacity: 0.8;
        margin-top: 0.25rem;
    }
    .prob-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }
    .prob-word {
        min-width: 120px;
        font-weight: 600;
        font-size: 0.95rem;
    }
    .prob-bar-bg {
        flex: 1;
        height: 10px;
        border-radius: 999px;
        background: rgba(128, 128, 128, 0.18);
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #6366f1, #10b981);
    }
    .prob-pct {
        min-width: 58px;
        text-align: right;
        font-variant-numeric: tabular-nums;
        font-size: 0.88rem;
        opacity: 0.82;
    }
    .token-chip {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        margin: 0.15rem 0.2rem 0.15rem 0;
        border-radius: 8px;
        font-size: 0.84rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        border: 1px solid rgba(16, 185, 129, 0.35);
        background: rgba(16, 185, 129, 0.10);
    }
    .token-chip-oov {
        display: inline-block;
        padding: 0.2rem 0.55rem;
        margin: 0.15rem 0.2rem 0.15rem 0;
        border-radius: 8px;
        font-size: 0.84rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        border: 1px solid rgba(239, 68, 68, 0.35);
        background: rgba(239, 68, 68, 0.10);
    }
    .stButton > button {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def find_model_path() -> str | None:
    for name in MODEL_CANDIDATES:
        path = os.path.join(BASE_DIR, name)
        if os.path.exists(path):
            return path
    # Fallback: detect any .h5 or .keras model file in the app folder
    for fname in sorted(os.listdir(BASE_DIR)):
        if fname.lower().endswith((".h5", ".keras")):
            return os.path.join(BASE_DIR, fname)
    return None


@st.cache_resource(show_spinner="Loading LSTM model, tokenizer, and sequence settings...")
def load_artifacts():
    try:
        from tensorflow.keras.models import load_model
        from tensorflow.keras.preprocessing.sequence import pad_sequences
    except ImportError as exc:
        return None, None, None, None, None, f"missing_tf:{exc}"

    model_path = find_model_path()
    if model_path is None:
        return None, None, None, None, None, f"Model file not found. Expected one of: {', '.join(MODEL_CANDIDATES)}"
    if not os.path.exists(TOKENIZER_PATH):
        return None, None, None, None, None, f"Tokenizer file not found: {os.path.basename(TOKENIZER_PATH)}"
    if not os.path.exists(MAX_LEN_PATH):
        return None, None, None, None, None, f"max_len file not found: {os.path.basename(MAX_LEN_PATH)}"

    try:
        model = load_model(model_path, compile=False)
        with open(TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        with open(MAX_LEN_PATH, "rb") as f:
            max_len = int(pickle.load(f))
    except Exception as exc:
        return None, None, None, None, None, f"Failed to load artifacts: {exc}"

    index_to_word = {idx: word for word, idx in tokenizer.word_index.items()}
    return model, tokenizer, max_len, index_to_word, pad_sequences, os.path.basename(model_path)


def clean_text(text: str, strip_punct: bool = True) -> str:
    text = text.lower().strip()
    if strip_punct:
        text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def predict_distribution(model, tokenizer, pad_sequences_fn, text: str, max_len: int, strip_punct: bool = True):
    processed = clean_text(text, strip_punct=strip_punct)
    seq = tokenizer.texts_to_sequences([processed])[0]
    padded = pad_sequences_fn([seq], maxlen=max_len, padding="pre")
    probs = np.asarray(model.predict(padded, verbose=0)[0], dtype=np.float64)
    return probs, seq, processed


def get_top_predictions(probs: np.ndarray, index_to_word: dict, top_k: int = 5):
    # Exclude padding token index 0 from candidate predictions
    safe_probs = probs.copy()
    if safe_probs.size > 0:
        safe_probs[0] = 0.0

    k = min(top_k, max(len(safe_probs) - 1, 1))
    top_indices = np.argsort(safe_probs)[::-1][:k]

    results = []
    for idx in top_indices:
        word = index_to_word.get(int(idx), "")
        if word:
            results.append((word, float(safe_probs[idx]), int(idx)))
    return results


def escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def analyze_tokens(text: str, tokenizer, strip_punct: bool = True):
    processed = clean_text(text, strip_punct=strip_punct)
    raw_words = processed.split()
    word_index = tokenizer.word_index
    num_words = getattr(tokenizer, "num_words", None)

    analysis = []
    for w in raw_words:
        idx = word_index.get(w)
        if idx is not None and (num_words is None or idx < num_words):
            analysis.append((w, idx, True))
        else:
            analysis.append((w, None, False))
    return analysis


# Header
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Next Word Prediction Studio</div>
        <p class="hero-sub">Interactive LSTM next-word prediction powered by your trained model, tokenizer, and sequence configuration.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load model and artifacts
model, tokenizer, max_len, index_to_word, pad_sequences_fn, load_status = load_artifacts()

if model is None:
    if isinstance(load_status, str) and load_status.startswith("missing_tf:"):
        st.error("TensorFlow / Keras is not installed in the current Python environment.")
        st.markdown(
            "Install the required dependencies and restart Streamlit:\n"
        )
        st.code("pip install -r requirements.txt", language="bash")
        st.info(
            "Expected model files in this folder:\n"
            "- `lstm_model .h5` (or any `.h5` / `.keras` model file)\n"
            "- `tokenizer.pkl`\n"
            "- `max_len.pkl`"
        )
    else:
        st.error(load_status)
    st.stop()

vocab_size = len(index_to_word)

# Initialize session state
if "seed_input" not in st.session_state:
    st.session_state.seed_input = "what are you"
if "last_predictions" not in st.session_state:
    st.session_state.last_predictions = None
if "last_seed" not in st.session_state:
    st.session_state.last_seed = ""
if "last_token_analysis" not in st.session_state:
    st.session_state.last_token_analysis = []


def set_seed_text(new_text: str):
    st.session_state.seed_input = new_text


def clear_all():
    st.session_state.last_predictions = None
    st.session_state.last_seed = ""
    st.session_state.last_token_analysis = []
    st.session_state.seed_input = ""


def append_word_and_predict(word: str, k: int, remove_punct: bool):
    current = st.session_state.seed_input.rstrip()
    updated = f"{current} {word}".strip() if current else word
    st.session_state.seed_input = updated
    probs, _, _ = predict_distribution(
        model, tokenizer, pad_sequences_fn, updated, max_len, strip_punct=remove_punct
    )
    st.session_state.last_predictions = get_top_predictions(probs, index_to_word, top_k=k)
    st.session_state.last_seed = updated
    st.session_state.last_token_analysis = analyze_tokens(updated, tokenizer, strip_punct=remove_punct)


# Sidebar controls
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K suggestions", min_value=3, max_value=15, value=5, step=1)
    strip_punct = st.checkbox(
        "Strip punctuation before predicting",
        value=True,
        help="Matches the training preprocessing in the notebook.",
    )


# Main tabs
tab_next, tab_info = st.tabs(["Predict Next Word", "Model & Vocabulary"])

with tab_next:
    st.subheader("Enter a phrase")

    example_prompts = [
        "what are you",
        "are you a",
        "the world as we",
        "there are only two",
        "it is our choices",
    ]
    ex_cols = st.columns(len(example_prompts))
    for col, prompt in zip(ex_cols, example_prompts):
        with col:
            st.button(
                prompt,
                key=f"ex_{prompt}",
                use_container_width=True,
                on_click=set_seed_text,
                args=(prompt,),
            )

    seed_text = st.text_input(
        "Seed text",
        key="seed_input",
        placeholder="Type a starting phrase, e.g. what are you",
        label_visibility="collapsed",
    )

    col_pred, col_clear = st.columns([2, 1])
    with col_pred:
        predict_clicked = st.button("Predict Next Word", type="primary", use_container_width=True)
    with col_clear:
        st.button("Clear", use_container_width=True, on_click=clear_all)

    if predict_clicked:
        if not seed_text.strip():
            st.warning("Please enter at least one word to predict the next word.")
        else:
            with st.spinner("Predicting..."):
                probs, seq, _ = predict_distribution(
                    model, tokenizer, pad_sequences_fn, seed_text, max_len, strip_punct=strip_punct
                )
                preds = get_top_predictions(probs, index_to_word, top_k=top_k)
                st.session_state.last_predictions = preds
                st.session_state.last_seed = seed_text.strip()
                st.session_state.last_token_analysis = analyze_tokens(
                    seed_text, tokenizer, strip_punct=strip_punct
                )
                if not seq:
                    st.info("None of the input words were found in the vocabulary — prediction is based on an empty sequence.")

    if st.session_state.last_predictions:
        preds = st.session_state.last_predictions
        best_word, best_conf, _ = preds[0]
        max_conf = max(best_conf, 1e-9)

        st.markdown(
            f"""
            <div class="prediction-banner">
                <div class="prediction-label">Top Predicted Next Word</div>
                <div class="prediction-word">{escape_html(best_word)}</div>
                <div class="prediction-conf">Confidence: {best_conf * 100:.2f}% &nbsp;|&nbsp; Combined preview: <strong>{escape_html(st.session_state.last_seed)} {escape_html(best_word)}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Click a suggestion to append it and predict the next word:**")
        chip_cols = st.columns(min(len(preds), 5))
        for i, (word, conf, _) in enumerate(preds[:5]):
            with chip_cols[i]:
                st.button(
                    f"+ {word} ({conf * 100:.1f}%)",
                    key=f"append_{i}_{word}",
                    use_container_width=True,
                    on_click=append_word_and_predict,
                    args=(word, top_k, strip_punct),
                )

        st.markdown(f"**Top {len(preds)} candidate probabilities**")
        bars_html = []
        for word, conf, _ in preds:
            width_pct = min((conf / max_conf) * 100.0, 100.0)
            bars_html.append(
                f"""
                <div class="prob-row">
                    <div class="prob-word">{escape_html(word)}</div>
                    <div class="prob-bar-bg">
                        <div class="prob-bar-fill" style="width: {width_pct:.1f}%;"></div>
                    </div>
                    <div class="prob-pct">{conf * 100:.2f}%</div>
                </div>
                """
            )
        st.markdown("".join(bars_html), unsafe_allow_html=True)

        if st.session_state.last_token_analysis:
            with st.expander("Inspect recognized tokens"):
                chips = []
                oov_count = 0
                for word, idx, in_vocab in st.session_state.last_token_analysis:
                    if in_vocab:
                        chips.append(f'<span class="token-chip">{escape_html(word)} #{idx}</span>')
                    else:
                        oov_count += 1
                        chips.append(f'<span class="token-chip-oov">{escape_html(word)} (OOV)</span>')
                st.markdown("".join(chips), unsafe_allow_html=True)
                if oov_count > 0:
                    st.caption(f"{oov_count} word(s) are out-of-vocabulary (ignored by the tokenizer).")
                else:
                    st.caption("All input words were recognized by the tokenizer.")


with tab_info:
    st.subheader("Model & Tokenizer Overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Vocabulary Size", f"{vocab_size:,}")
    m2.metric("Max Sequence Length", f"{max_len}")
    m3.metric("Total Parameters", f"{model.count_params():,}")

    st.markdown("**Vocabulary Lookup**")
    lookup_word = st.text_input("Check if a word exists in the tokenizer", placeholder="e.g. miracle, thinking, love")
    if lookup_word.strip():
        w = clean_text(lookup_word, strip_punct=True)
        idx = tokenizer.word_index.get(w)
        if idx is not None:
            count = getattr(tokenizer, "word_counts", {}).get(w, "N/A")
            st.success(f"`{w}` is in the vocabulary — **Token ID:** `{idx}` | **Training Count:** `{count}`")
        else:
            st.warning(f"`{w}` is not in the tokenizer vocabulary.")

    word_counts = getattr(tokenizer, "word_counts", None)
    if word_counts:
        st.markdown("**Top 20 Most Frequent Words in Training Data**")
        top_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        df_top = pd.DataFrame(top_words, columns=["Word", "Count"]).set_index("Word")
        st.bar_chart(df_top, height=300)

    with st.expander("Model Architecture Summary"):
        summary_lines = []
        model.summary(print_fn=lambda line: summary_lines.append(line))
        st.code("\n".join(summary_lines), language=None)
