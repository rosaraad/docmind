# 📄 DocMind

**Ask questions. Explore documents. Find answers.**

DocMind is an AI-powered document question-answering application built with **Retrieval-Augmented Generation (RAG)**. It allows users to upload multiple PDF documents, ask questions about their content, and receive context-aware answers grounded in the uploaded files.

Instead of searching through documents manually, DocMind retrieves relevant information and uses Google Gemini to generate answers, with references to the original documents.

## 🌐 Live Demo

[DocMind](https://docmind-multi-rag.onrender.com/)

## 📸 Preview

![DocMind Preview](./assets/desktop-preview.png)

## 🎥 Demo

![DocMind Demo](./assets/demo.gif)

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
├── assets/
│   ├── demo.gif
│   ├── dekstop-preview.png
├── rag/
│   ├── __init__.py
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
├── tests/
│   ├── unit/
│   │   ├── test_chunking.py
│   │   ├── test_embeddings.py
│   │   ├── test_generation.py
│   │   ├── test_pdf_processing.py
│   │   └── test_retrieval.py
│   ├── integration/
│   │   └── test_rag_pipeline.py
│   ├── api/
│   │   └── test_api.py
│   └── evaluation/
│       ├── documents/
│       │   └── harry_potter.pdf
│       ├── dataset.json
│       ├── check_ragas.py
│       ├── test_rag_evaluation.py
│       ├── results.json
│       └── evaluation_chart.png
├── pytest.ini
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

## 📊 RAG Evaluation

The RAG system was evaluated using **Ragas** to measure the quality of generated answers and retrieved contexts.

Three evaluation metrics were used:

- **Faithfulness:** Measures how well the generated answer is supported by the retrieved context, helping identify unsupported or hallucinated claims.
- **Context Precision:** Measures whether the retrieved contexts are relevant to answering the question and appear in a useful ranking.
- **Context Recall:** Measures how much of the information required by the reference answer is covered by the retrieved contexts.

### Evaluation Results

The initial evaluation was performed on **33 answerable question samples**.

| Metric | Score |
|---|---:|
| Faithfulness | 0.8962 |
| Context Precision | 0.9192 |
| Context Recall | 1.0000 |

These results indicate that the system achieved high context relevance and coverage, while most generated answers were supported by the retrieved information.

*Note: These are preliminary evaluation results based on 33 samples.*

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
