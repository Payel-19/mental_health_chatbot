# 💬 AI Mental Health Companion

An **Emotion-Aware, Voice-Enabled AI Chatbot** designed to provide empathetic conversations, track emotional trends, and deliver personalized responses using local LLMs.

---

## Overview

The **AI Mental Health Companion** is an intelligent chatbot that combines:

*  Emotion Detection (NLP-based)
*  Voice Interaction (Speech-to-Text)
*  Conversational AI (Local LLM via Ollama)
*  Emotion Analytics Dashboard
*  Memory-based Personalization (Vector DB)

Unlike typical chatbots, this system is designed to **understand emotional context**, maintain **conversation memory**, and provide **supportive, human-like responses**.

---

##  Key Features

###  Emotion-Aware AI

* Detects user emotions using transformer models
* Adapts responses based on emotional state
* Tracks emotional patterns over time

###  Voice-Enabled Interaction

* Supports real-time speech input
* Converts voice → text using SpeechRecognition
* Enhances accessibility and usability

###  Memory-Based Personalization

* Short-term memory (recent conversation)
* Long-term memory using vector embeddings (ChromaDB)
* Retrieves relevant past interactions for better responses

###  Emotion Dashboard

* Visualizes emotional trends
* Helps identify patterns in user mood
* Built using Pandas + Matplotlib

### Offline AI (No API Cost)

* Uses local LLM via Ollama
* No dependency on paid APIs
* Ensures privacy and low latency

---

##  Tech Stack

| Component     | Technology                                 |
| ------------- | ------------------------------------------ |
| Frontend      | Streamlit                                  |
| LLM           | Ollama (Local Models: TinyLlama / Mistral) |
| NLP Models    | HuggingFace Transformers                   |
| Memory        | ChromaDB                                   |
| Embeddings    | Sentence Transformers                      |
| Voice         | SpeechRecognition                          |
| Visualization | Matplotlib, Pandas                         |

---

##  Features Snapshot
<img width="1015" height="619" alt="Screenshot 2026-04-22 165223" src="https://github.com/user-attachments/assets/2c1b2eb9-f4f1-4ffb-b2a6-d5421640f9a2" />

*  ChatGPT-style conversational UI
*  Voice input support
*  Intelligent memory recall
*  Real-time emotion visualization

---

## ⚙️ Installation

###  Clone Repository

```bash
git clone https://github.com/your-username/ai-mental-health-chatbot.git
cd ai-mental-health-chatbot
```

###  Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

###  Install Dependencies

```bash
pip install -r requirements.txt
```

---

##  Setup Ollama (Local LLM)

Download and install:
👉 https://ollama.com

### Pull lightweight model:

```bash
ollama pull tinyllama
```

### Run model:

```bash
ollama run tinyllama
```

---

##  Run Application

```bash
streamlit run app.py
```

Open in browser:

```
http://localhost:8501
```

---

##  Project Structure

```
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

##  Use Cases

* Mental wellness support systems
* AI-based emotional assistants
* Personalized conversational agents
* Human-AI interaction research

---

##  Disclaimer

This project is **not a replacement for professional medical advice**.
It is designed for **supportive conversation only**.

---

##  Future Enhancements

*  Cloud deployment (Streamlit Cloud / AWS)
*  Mobile app integration
*  Advanced memory (RAG pipelines)
*  Integration with real mental health resources
*  Emotion prediction & alerts

---

## ⭐ If you like this project

Give it a ⭐ on GitHub — it helps a lot!
