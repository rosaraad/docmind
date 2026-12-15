# 📄 DocMind Multi-RAG

**Ask questions. Explore documents. Find answers.**

DocMind is an AI-powered document question-answering application built with **Retrieval-Augmented Generation (RAG)**. It allows users to upload multiple PDF documents, ask questions about their content, and receive context-aware answers grounded in the uploaded files.

Instead of searching through documents manually, DocMind retrieves relevant information and uses Google Gemini to generate answers, with references to the original documents.

## 🌐 Live Demo

[DocMind](https://docmind-multi-rag.onrender.com/)

## ✨ Features

- Upload and process multiple PDF files.
- Extract and organize document content by page.
- Retrieve relevant text using semantic search.
- Generate answers with Google Gemini.
- Display source documents, page numbers, and similarity scores.
- Process uploaded files in memory without saving them to disk.

## 🛠️ Built With

- Python
- FastAPI
- Google Gemini
- FAISS
- NumPy
- PyMuPDF
- HTML, CSS, JavaScript

## 📁 Project Structure

```text
docmind-multi-rag/
├── app.py
├── rag/
│   ├── pdf_processing.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── retrieval.py
│   └── generation.py
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── app.js
├── notebooks/
│   └── rag_tutorial.ipynb
├── requirements.txt
└── README.md
```

## 🔄 RAG Pipeline

```text
PDF Documents
      ↓
Text Extraction
      ↓
Text Chunking
      ↓
Embedding Generation
      ↓
FAISS Retrieval
      ↓
Gemini Answer Generation
      ↓
Answer + Sources
```

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/rosaraad/docmind-multi-rag.git
cd docmind-multi-rag
```

**2. Create and Activate a Virtual Environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

**3. Install Dependencies**

```bash
pip install -r requirements.txt
```

**4. Run Locally**

```bash
uvicorn app:app --reload
```

Open your browser at:

```text
http://127.0.0.1:8000
```

## 📓 Educational Notebook

Explore `notebooks/rag_tutorial.ipynb` for a step-by-step implementation of the core RAG workflow.

## 👩‍💻 Author

**Rosa Raad**

[GitHub](https://github.com/rosaraad)