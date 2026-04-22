import streamlit as st
import requests
from transformers import pipeline
import speech_recognition as sr
import pandas as pd
import matplotlib.pyplot as plt
import chromadb
from sentence_transformers import SentenceTransformer

# CONFIG

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral"   # 🔥 better than llama3 (faster & stable)

# PAGE CONFIG

st.set_page_config(page_title="Mental Health AI", page_icon="💬", layout="centered")

# MODERN UI CSS

st.markdown("""
<style>
.stApp {
    background-color: #0f172a;
    color: white;
}

.main {
    max-width: 800px;
    margin: auto;
}

/* Sticky Header */
.header {
    position: sticky;
    top: 0;
    background: #020617;
    padding: 18px;
    z-index: 999;
    border-bottom: 1px solid #1e293b;
    text-align: center;
}

/* Chat spacing */
.chat-container {
    padding-bottom: 10px;
    padding-bottom: 100px;
}

/* USER MESSAGE */
[data-testid="stChatMessage"][data-testid*="user"] {
    background-color: #1e293b;
    color: white !important;
    border-radius: 12px;
    padding: 10px;
}

/* BOT MESSAGE */
[data-testid="stChatMessage"][data-testid*="assistant"] {
    background-color: #020617;
    color: #f8fafc !important;
    border-radius: 12px;
    padding: 10px;
}

/* Input box */
.stChatInput > div {
    border-radius: 20px !important;
    border: 1px solid #334155;
}

/* Button */
.stButton button {
    border-radius: 10px;
    background-color: #2563eb;
    color: white;
}

/* Card section */
.section {
    background: #020617;
    padding: 15px;
    border-radius: 10px;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# HEADER

st.markdown("""
<div class="header">
    <h2>💬 Mental Health Companion</h2>
    <p style="color:#94a3b8;">Emotion-aware • Voice-enabled • Private AI</p>
</div>
""", unsafe_allow_html=True)

# LOAD MODELS

@st.cache_resource
def load_models():
    emotion = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=1
    )
    sentiment = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )
    return emotion, sentiment

emotion_model, sentiment_model = load_models()

# VECTOR DB (LONG MEMORY)

client_db = chromadb.Client()
collection = client_db.get_or_create_collection("memory")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# SESSION STATE

if "messages" not in st.session_state:
    st.session_state.messages = []

if "emotion_history" not in st.session_state:
    st.session_state.emotion_history = []

# VOICE INPUT

def get_voice_input():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.toast("🎙 Listening...")
        audio = r.listen(source)

    try:
        return r.recognize_google(audio)
    except:
        return ""

# SAFE OLLAMA CALL (FIXED BUG)

def generate_llm_response(prompt):
    try:
        res = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": False},
            timeout=60
        )

        data = res.json()

        if "response" in data:
            return data["response"].strip()

        elif "error" in data:
            return f"⚠️ Ollama Error: {data['error']}"

        else:
            return f"⚠️ Unexpected response: {data}"

    except requests.exceptions.ConnectionError:
        return "❌ Ollama not running. Run: ollama run mistral"

    except Exception as e:
        return f"⚠️ Request failed: {str(e)}"

# RESPONSE LOGIC

def generate_response(user_input):

    emotion = emotion_model(user_input)[0][0]["label"]
    sentiment = sentiment_model(user_input)[0]["label"]

    st.session_state.emotion_history.append(emotion)

    # Long-term memory retrieval
    query_emb = embedder.encode(user_input).tolist()
    results = collection.query(query_embeddings=[query_emb], n_results=2)

    retrieved = ""
    if results["documents"]:
        retrieved = " ".join(results["documents"][0])

    # Short-term memory
    history = ""
    for msg in st.session_state.messages[-6:]:
        history += f"{msg['role']}: {msg['content']}\n"

    prompt = f"""
You are a compassionate mental health assistant.

Emotion: {emotion}
Sentiment: {sentiment}

Past memory:
{retrieved}

Conversation:
{history}

User: {user_input}

Respond with empathy, validation, and gentle advice.
"""

    response = generate_llm_response(prompt)

    # Store in vector DB
    emb = embedder.encode(user_input).tolist()
    collection.add(
        documents=[user_input],
        embeddings=[emb],
        ids=[str(len(st.session_state.messages))]
    )

    return response

# CHAT DISPLAY

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

st.markdown('</div>', unsafe_allow_html=True)

# INPUT SECTION

col1, col2 = st.columns([6,1])

with col1:
    user_input = st.chat_input("Type your thoughts...")

with col2:
    if st.button("🎙"):
        voice_text = get_voice_input()
        if voice_text:
            user_input = voice_text
            st.toast(f"You said: {voice_text}")

# HANDLE MESSAGE

if user_input:

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = generate_response(user_input)
            st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# EMOTION DASHBOARD

st.markdown('<div class="section">', unsafe_allow_html=True)
st.subheader("📊 Emotion Dashboard")

if st.session_state.emotion_history:
    df = pd.DataFrame(st.session_state.emotion_history, columns=["Emotion"])
    counts = df["Emotion"].value_counts()

    fig, ax = plt.subplots()
    counts.plot(kind="bar", ax=ax)
    ax.set_title("Emotion Distribution")

    st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)