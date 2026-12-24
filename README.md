# Next Word Prediction Studio (LSTM)

Interactive Streamlit UI for the trained LSTM next-word prediction model.

## Files

- `app.py` — Streamlit web application
- `lstm_model .h5` — Trained Keras LSTM model (`Embedding -> LSTM -> Dense`)
- `tokenizer.pkl` — Fitted Keras `Tokenizer`
- `max_len.pkl` — Maximum padded sequence length (`745`)
- `requirements.txt` — Python dependencies
- `render.yaml` — Render deployment configuration (Blueprint)

## Live Demo

🚀 **Live App on Render:** https://next-word-prediction-lstm-bd7g.onrender.com

*(Note: Deployed on Render's free tier — the first request after inactivity may take ~30–60 seconds to wake up.)*

### Deploy Your Own Copy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://dashboard.render.com/blueprint/new?repo=https://github.com/luckysingh708051-ai/Word_prediction)

Click the button above (or open the [Render Blueprint deploy link](https://dashboard.render.com/blueprint/new?repo=https://github.com/luckysingh708051-ai/Word_prediction)) to deploy your own instance using `render.yaml`.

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
