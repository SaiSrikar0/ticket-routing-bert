import streamlit as st
import tensorflow as tf
import numpy as np
import json
from tensorflow.keras.layers import Embedding, Dense, LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D, TextVectorization

st.set_page_config(
    page_title="Ticket Routing Intelligence",
    page_icon="📥",
    layout="wide",
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(15, 23, 42) 0%, rgb(30, 41, 59) 90%);
        color: #f1f5f9;
    }
    .header-container {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2.5rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        text-align: center;
    }
    .title-gradient {
        background: linear-gradient(135deg, #38bdf8 0%, #0369a1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #cbd5e1;
        font-size: 1.2rem;
        font-weight: 300;
    }
    .card {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.05);
        margin-bottom: 1rem;
    }
    .dept-card {
        padding: 1.5rem;
        border-radius: 12px;
        margin-top: 1rem;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class='header-container'>
        <div class='title-gradient'>📥 Help-Desk Keras Classifier (BERT-style)</div>
        <div class='subtitle'>Encoder-Only Custom Transformer support ticket router</div>
    </div>
""", unsafe_allow_html=True)

# Recreate custom layers
class PositionalEmbeddings(tf.keras.layers.Layer):
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_embedding = Embedding(vocab_size, embed_dim)
        self.position_embedding = Embedding(sequence_length, embed_dim)
        self.sequence_length = sequence_length
    def call(self, inputs):
        length = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=length, delta=1)
        embedded_tokens = self.token_embedding(inputs)
        embedded_positions = self.position_embedding(positions)
        return embedded_tokens + embedded_positions

class TransformerEncoder(tf.keras.layers.Layer):
    def __init__(self, embed_dim, dense_dim, num_heads, **kwargs):
        super().__init__(**kwargs)
        self.attention = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.dense_proj = tf.keras.Sequential([
            Dense(dense_dim, activation="relu"),
            Dense(embed_dim)
        ])
        self.layernorm1 = LayerNormalization()
        self.layernorm2 = LayerNormalization()
    def call(self, inputs):
        attention_output = self.attention(inputs, inputs)
        proj_input = self.layernorm1(inputs + attention_output)
        proj_output = self.dense_proj(proj_input)
        return self.layernorm2(proj_input + proj_output)

@st.cache_resource
def load_assets():
    with open('vocab.json', 'r') as f:
        vocab = json.load(f)
        
    vocab_size = 1000
    sequence_length = 15
    embed_dim = 128
    dense_dim = 256
    num_heads = 4
    
    # Rebuild TextVectorization
    vectorizer = TextVectorization(
        max_tokens=vocab_size, output_mode="int", output_sequence_length=sequence_length, vocabulary=vocab
    )
    
    # Rebuild Model structure
    inputs = tf.keras.Input(shape=(None,), dtype="int64")
    x = PositionalEmbeddings(sequence_length, vocab_size, embed_dim)(inputs)
    x = TransformerEncoder(embed_dim, dense_dim, num_heads)(x)
    x = GlobalAveragePooling1D()(x)
    outputs = Dense(4, activation="softmax")(x)
    bert = tf.keras.Model(inputs, outputs)
    
    bert.load_weights('bert_weights.weights.h5')
    return bert, vectorizer

try:
    bert, vectorizer = load_assets()
except Exception as e:
    st.error(f"Error loading model weights or vocab: {e}. Run the Jupyter Notebook first.")
    st.stop()

categories = ['Billing & Payments', 'Technical Support', 'Sales & Accounts', 'General Inquiries']

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("<div class='card'><h4>🎫 Submit Ticket</h4>", unsafe_allow_html=True)
    ticket_text = st.text_area("Paste customer message here:", height=150,
                               placeholder="I was charged for a subscription update but I cancelled it last week. Please issue a refund!")
    
    presets = {
        "Refund inquiry (Billing)": "Hi, I have a double charge on my Visa card for order number 9845. Please check.",
        "Server Connection Error (Tech)": "We are getting connection pool timeouts from the central database. The main server might be overloaded.",
        "Enterprise Upgrade Option (Sales)": "Interested in upgrading our developers account to Enterprise with custom SLAs. Can we hop on a call?"
    }
    
    preset_choice = st.selectbox("Or choose a sample ticket:", ["Select..."] + list(presets.keys()))
    if preset_choice != "Select...":
        ticket_text = presets[preset_choice]
        
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card'><h4>⚡ AI Routing Engine</h4>", unsafe_allow_html=True)
    if ticket_text.strip() != "":
        tokenized_test = vectorizer([ticket_text])
        prediction = bert(tokenized_test)
        probs = prediction[0].numpy()
        pred_idx = np.argmax(probs)
        
        colors = ['#10b981', '#f59e0b', '#3b82f6', '#8b5cf6']
        bg_colors = ['rgba(16,185,129,0.1)', 'rgba(245,158,11,0.1)', 'rgba(59,130,246,0.1)', 'rgba(139,92,246,0.1)']
        
        st.markdown(f"""
            <div class='dept-card' style='background: {bg_colors[pred_idx]}; border: 1px solid {colors[pred_idx]}; color: {colors[pred_idx]}'>
                <h3 style='margin:0;'>{categories[pred_idx]}</h3>
                <p style='margin:5px 0 0 0; font-size:1rem; color:#cbd5e1;'>Confidence Score: {probs[pred_idx]:.2%}</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<h5 style='margin-top:1.5rem;'>Confidence metrics across departments:</h5>", unsafe_allow_html=True)
        for idx, cat in enumerate(categories):
            col_a, col_b = st.columns([1, 3])
            col_a.text(cat)
            col_b.progress(float(probs[idx]))
    else:
        st.info("Input a support ticket to trigger the classifier.")
    st.markdown("</div>", unsafe_allow_html=True)
