# Next Word Prediction Studio (LSTM)

Interactive Streamlit UI for the trained LSTM next-word prediction model.

## Files

- `app.py` — Streamlit web application
- `lstm_model .h5` — Trained Keras LSTM model (`Embedding -> LSTM -> Dense`)
- `tokenizer.pkl` — Fitted Keras `Tokenizer`
- `max_len.pkl` — Maximum padded sequence length (`745`)
- `requirements.txt` — Python dependencies
- `render.yaml` — Render deployment configuration (Blueprint)

## Live Demo / Deploy on Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://dashboard.render.com/blueprint/new?repo=https://github.com/luckysingh708051-ai/Word_prediction)

Click the button above (or open the [Render Blueprint deploy link](https://dashboard.render.com/blueprint/new?repo=https://github.com/luckysingh708051-ai/Word_prediction)) to deploy this app on Render using `render.yaml`.

*(Once your Render service is live, share the generated `https://<your-app>.onrender.com` URL to replace or list it here.)*

## Setup & Run

1. Open a terminal in this folder and install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Launch the UI:

   ```bash
   streamlit run app.py
   ```

3. Open in your browser:

   - **Local URL:** http://localhost:8501

   *(Note: If you use Anaconda and already have TensorFlow installed in a conda environment, activate that environment first before running `streamlit run app.py`.)*

## Features

- **Predict Next Word**: Type a phrase (or pick an example), view the top predicted word, confidence bars for top-K candidates, one-click word appending, and recognized/OOV token inspection.
- **Model & Vocabulary**: Check vocabulary size, `max_len`, parameter count, search words in the tokenizer, view the top 20 most frequent words, and inspect the model architecture summary.
