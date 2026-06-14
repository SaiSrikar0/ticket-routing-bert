# Topic 10: Encoder-Only BERT-style Classifier

This folder contains a complete assignment on building, training, and deploying an Encoder-Only Transformer (similar to BERT) from scratch in Keras for customer support ticket routing.

## 📊 Dataset
*   **Source**: Custom customer support inquiries across 4 intents:
    *   `Billing & Payments` (Class 0)
    *   `Technical Support` (Class 1)
    *   `Sales & Accounts` (Class 2)
    *   `General Inquiries` (Class 3)

## 🧠 Model Architecture
*   **Framework**: TensorFlow/Keras (custom sub-classes from scratch)
*   **Custom Layers**:
    *   `PositionalEmbeddings`
    *   `TransformerEncoder`: Standard bidirectional multi-head self-attention block.
    *   `GlobalAveragePooling1D`: Sequence feature aggregation.
    *   `Dense` Classifier Output (4 classes, Softmax activation).
*   **Parameters**: Embedding dimension 128, FFN dimension 256, 4 heads.
*   **Optimizer**: Adam
*   **Loss**: Sparse Categorical Cross-Entropy

## 📂 Directory Files
*   `bert.ipynb`: Jupyter notebook showing corpus vectorization, encoder block modeling, training, classification metrics, and tests.
*   `bert_weights.weights.h5`: Saved encoder-only classifier weights.
*   `vocab.json`: Vocabulary dictionary list.
*   `app.py`: Streamlit ticketing system frontend.
*   `requirements.txt`: Python package requirements.

## 🚀 How to Run

1.  Navigate to this directory:
    ```bash
    cd "c:\Users\bsais\OneDrive\Desktop\aiml-ds\week 21\assignment\10_bert"
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the Streamlit application:
    ```bash
    streamlit run app.py
    ```
