# Emotion-Aware Chatbot (EA-Chatbot)

An **emotion-aware conversational assistant** powered by a hybrid **Bidirectional LSTM + 1D CNN** deep learning model in **TensorFlow/Keras** and a **Tkinter** desktop GUI. Trained on a 40,000-tweet emotion dataset, the chatbot infers user emotion in real time and selects contextually empathetic responses.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-BiLSTM%20%2B%20Conv1D-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20%26%20Evaluation-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-2EA44F?style=flat)

---

## Overview

Standard chatbots respond uniformly regardless of the user's emotional tone. **EA-Chatbot** combines social text preprocessing, deep sequence-and-convolution classification, and emotion-conditioned response retrieval to deliver empathetic multi-turn replies:

- **Exploratory Data Analysis & Baseline (`chatbot.ipynb`):** Analyzed 40,000 labeled tweets across 13 raw sentiment categories, evaluating character/token length distributions and benchmarking a Multinomial Naive Bayes Bag-of-Words baseline (`22.5%` validation accuracy) before consolidating labels into core emotion classes (`happiness`, `sadness`, `worry`, `neutral`, `love`, and `other`).
- **Social Text Preprocessing (`preprocessing.py`):** Cleans URLs, `@mentions`, repeated character elongations, and punctuation noise while normalizing negations (`can't` $\rightarrow$ `can not`, `n't` $\rightarrow$ `not`).
- **Hybrid BiLSTM + CNN Classifier (`training.py`):** Combines a 500-dimensional Embedding layer, SpatialDropout1D, Bidirectional LSTM, and Conv1D with dual Global Average + Global Max pooling.
- **Interactive Desktop GUI (`chatbot_gui.py` & `response.py`):** Tkinter chat interface that runs real-time emotion inference on user input and samples matching responses from emotion-specific text banks.

---

## Model Architecture (LSTM + CNN)

```text
Input Sequence (max_len = 100, vocab_size = 10,000)
        │
        ▼
Embedding Layer (dim = 500) + SpatialDropout1D (0.2)
        │
        ▼
Bidirectional LSTM (128 units, dropout = 0.1, recurrent_dropout = 0.1)
        │
        ▼
Conv1D (64 filters, kernel_size = 3, glorot_uniform)
        │
        ├──► GlobalAveragePooling1D ──┐
        │                             ├──► Concatenate ──► Dense (Softmax) ──► Emotion Prediction
        └──► GlobalMaxPooling1D ──────┘
```

---

## Required Artifacts to Run the GUI

Before launching `chatbot_gui.py`, ensure the following trained artifacts and response files are present in your working directory:

1. **Saved Model Weights:** `model_with_weight.h5` (trained BiLSTM + Conv1D weights)
2. **Saved Tokenizer:** `tokenizer_2.pickle` (fitted Keras `Tokenizer`)
3. **Saved Label Encoder:** `encoder_2.pickle` (fitted `LabelBinarizer` mapping class indices to emotion labels)
4. **Emotion Response Banks (`./output/`):** Plain-text files matching each classified emotion (`happiness.txt`, `sadness.txt`, `worry.txt`, `neutral.txt`, `love.txt`), with one candidate response per line.

---

## Dependencies & Quickstart

### Prerequisites
Install the required third-party Python packages (standard library modules `re`, `pathlib`, `pickle`, `random`, `time`, and `tkinter` come bundled with standard Python installations):

```bash
pip install pandas numpy tensorflow keras scikit-learn nltk textblob matplotlib seaborn wordcloud
```

### Running the Pipeline & GUI

```bash
# 1. Clone the repository
git clone [https://github.com/SabaJazi/EA-chatbot.git](https://github.com/SabaJazi/EA-chatbot.git)
cd EA-chatbot

# 2. (Optional) Preprocess raw tweets and train the BiLSTM + Conv1D model
python preprocessing.py
python training.py

# 3. Launch the interactive Tkinter chatbot GUI
python chatbot_gui.py
```
