# Next Word Prediction Studio (LSTM)

Interactive Streamlit UI for the trained LSTM next-word prediction model.

## Files

- `app.py` — Streamlit web application
- `lstm_model .h5` — Trained Keras LSTM model (`Embedding -> LSTM -> Dense`)
- `tokenizer.pkl` — Fitted Keras `Tokenizer`
- `max_len.pkl` — Maximum padded sequence length (`745`)
- `requirements.txt` — Python dependencies

## Setup & Run

1. Open a terminal in this folder and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Launch the UI:

   ```bash
   streamlit run app.py
   ```

   *(Note: If you use Anaconda and already have TensorFlow installed in a conda environment, activate that environment first before running `streamlit run app.py`.)*

## Features

- **Predict Next Word**: Type a phrase (or pick an example), view the top predicted word, confidence bars for top-K candidates, one-click word appending, and recognized/OOV token inspection.
- **Model & Vocabulary**: Check vocabulary size, `max_len`, parameter count, search words in the tokenizer, view the top 20 most frequent words, and inspect the model architecture summary.
