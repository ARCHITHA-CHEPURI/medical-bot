# 🩺 Medical Chatbot using Retrieval-Augmented Generation (RAG)

## 📌 Overview
This project implements a domain-specific AI medical chatbot that provides accurate and context-aware responses using **Retrieval-Augmented Generation (RAG)**. Unlike general-purpose AI chatbots, the system retrieves information only from verified medical documents, reducing hallucinations and improving response reliability.

## 🚀 Features
- 📄 Answers medical queries using verified medical documents
- 🔍 Retrieval-Augmented Generation (RAG) architecture
- 🧠 Semantic search using FAISS vector database
- 🤖 Context-aware response generation with an LLM
- ⚡ Fast and accurate document retrieval
- 🔒 Reduced hallucinations through domain-specific knowledge
- ⚠️ Medical disclaimer for ethical usage

## 🛠️ Tech Stack
- Python
- LangChain
- FAISS
- Google Gemini / OpenAI LLM
- Hugging Face Embeddings (or Google Embeddings)
- Streamlit / Gradio (UI)
- PyPDF / Document Loader

## 📂 Project Workflow
1. Load verified medical documents.
2. Split documents into smaller chunks.
3. Generate semantic embeddings.
4. Store embeddings in a FAISS vector database.
5. Receive user medical query.
6. Retrieve relevant document chunks.
7. Generate a context-aware response using the LLM.
8. Display the response with appropriate medical guidance.

## 📁 Project Structure

```
Medical-Chatbot/
│── data/                 # Medical documents
│── vectorstore/          # FAISS index
│── app.py                # Main application
│── rag_pipeline.py       # RAG implementation
│── embeddings.py         # Embedding generation
│── requirements.txt
│── README.md
```

## ▶️ Installation

```bash
git clone https://github.com/your-username/Medical-Chatbot.git
cd Medical-Chatbot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📊 Architecture

```
Medical Documents
        │
        ▼
 Document Chunking
        │
        ▼
 Embedding Generation
        │
        ▼
 FAISS Vector Database
        │
        ▼
 User Query
        │
        ▼
 Similarity Search
        │
        ▼
 Retrieved Context + Query
        │
        ▼
 Large Language Model
        │
        ▼
 Medical Response
```

## 🎯 Advantages
- Improves response accuracy
- Reduces AI hallucinations
- Uses trusted medical knowledge
- Fast semantic search with FAISS
- Supports ethical AI-based healthcare assistance

## ⚠️ Disclaimer
This chatbot is intended for **educational and preliminary informational purposes only**. It does **not** replace professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.

## 👨‍💻 Author
**Architha**
