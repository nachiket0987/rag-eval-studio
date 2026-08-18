<div align="center">

# ⚡ RAG-Eval-Studio
### Enterprise RAG Evaluation & Hallucination Benchmarking Suite

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-00599C?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![RAGAS Framework](https://img.shields.io/badge/RAGAS-Evaluation-FF6F61?style=for-the-badge)](https://github.com/explodinggradients/ragas)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

*An end-to-end framework for evaluating Retrieval-Augmented Generation (RAG) pipelines, quantifying LLM hallucinations, and benchmarking open-source language models using synthetic evaluation datasets.*

[Key Features](#-key-features) • [Architecture](#-system-architecture--workflow) • [Benchmarks](#-evaluation-benchmarks--findings) • [Quickstart](#-installation--quickstart) • [Roadmap](#-roadmap--future-enhancements) • [Author](#-author--contact)

---

</div>

## 📌 Executive Summary & Problem Statement

Deploying Retrieval-Augmented Generation (RAG) applications to production presents a critical challenge: **verifying that LLM-generated answers are strictly factual, complete, and grounded in retrieved context.** Standard metrics like BLEU or ROUGE fail to measure semantic accuracy or subtle hallucinations.

**RAG-Eval-Studio** addresses this bottleneck by integrating **LangChain**, **FAISS vector search**, **BAAI embeddings**, and **RAGAS** automated evaluation metrics. It systematically stress-tests open-source models (`LLaMA-2`, `Falcon`) against technical domain knowledge, producing actionable quantitative scores across **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**.

---

## 🌟 Key Features

| Feature | Capability | Technology Stack |
| :--- | :--- | :--- |
| **Factual Ingestion & Indexing** | Web scraping & recursive chunking of complex technical corpora | LangChain, `WebBaseLoader`, `RecursiveCharacterTextSplitter` |
| **High-Density Vector Search** | Semantic embedding generation and cosine similarity retrieval | BAAI (`bge-large-en-v1.5`), `FAISS` Vector DB |
| **Open-Source LLM Q&A** | Context-grounded Q&A execution with customized prompt templates | HuggingFace Pipeline (`LLaMA2-7B-Chat`, `Falcon-7B`) |
| **Synthetic Testset Generation** | Automated synthesis of multi-type test cases (*Simple*, *Reasoning*, *Multi-Context*) | RAGAS `TestsetGenerator`, OpenAI `gpt-4o` |
| **Multi-Metric Hallucination Scoring**| Quantitative scoring (0.0 to 1.0) of hallucination rates and retrieval noise | RAGAS Metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`) |

---

## 🏗️ System Architecture & Workflow

```
               ┌────────────────────────────────────────────────────────┐
               │              DATA INGESTION & PREPROCESSING             │
               │   WebBaseLoader ──► RecursiveCharacterTextSplitter     │
               └───────────────────────────┬────────────────────────────┘
                                           │
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │             VECTOR EMBEDDING & INDEXING LAYER           │
               │    BAAI/bge-large-en-v1.5 ──► FAISS In-Memory Store    │
               └───────────────────────────┬────────────────────────────┘
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    ▼                                             ▼
┌───────────────────────────────────────┐     ┌───────────────────────────────────────┐
│     RETRIEVAL-AUGMENTED GENERATION    │     │      SYNTHETIC TESTSET GENERATION     │
│   RetrievalQA + Open-Source LLMs      │     │    RAGAS TestsetGenerator Engine    │
│    (LLaMA2-7B / Falcon-7B-Instruct)   │     │ (Simple, Reasoning, Multi-Context)    │
└───────────────────┬───────────────────┘     └───────────────────┬───────────────────┘
                    │                                             │
                    └──────────────────────┬──────────────────────┘
                                           ▼
               ┌────────────────────────────────────────────────────────┐
               │               RAGAS MULTI-METRIC EVALUATION            │
               │  • Faithfulness              • Context Precision       │
               │  • Answer Relevancy          • Context Recall          │
               │  • Answer Correctness                                  │
               └────────────────────────────────────────────────────────┘
```

1. **Ingestion & Indexing:** Extracts unstructured web data, splits passages into semantically balanced text chunks, and builds a FAISS vector index.
2. **Retrieval-Augmented Q&A:** Queries top-$k$ nearest neighbor vectors to formulate grounded prompts for local Hugging Face model inference.
3. **Synthetic Testset Generation:** Leverages LLM reasoning to automatically construct ground-truth evaluation pairs across three difficulty tiers.
4. **Quantitative Evaluation:** Evaluates generated responses against retrieved context and ground-truth text to pinpoint exact failure modes.

---

## 📈 Evaluation Benchmarks & Findings

Testing conducted against the **HuggingFace Hallucinations Leaderboard** technical dataset:

### 1️⃣ Vector Retrieval Distance & Relevance
- **Cosine L2 Distance (`similarity_search_with_score` - lower is better):**
  - Chunk 1: `0.4172` | Chunk 2: `0.4244` | Chunk 3: `0.4498`
- **Normalized Relevance Score (`similarity_search_with_relevance_scores` - higher is better):**
  - Chunk 1: `0.7050` | Chunk 2: `0.6999` | Chunk 3: `0.6819`

### 2️⃣ RAGAS Multi-Metric Benchmark Performance Table

| Question Type | Question Prompt | Faithfulness | Answer Relevancy | Context Recall | Context Precision | Answer Correctness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Simple QA 1** | *What types of examples are included in HaluEval?* | **1.000** | **0.941** | **1.000** | **1.000** | **0.613** |
| **Simple QA 2** | *How is model performance evaluated in IFEval?* | **1.000** | **0.935** | **1.000** | **1.000** | **0.656** |
| **Reasoning** | *Which models achieved best results in IFEval & sizes?* | **0.000** | **0.886** | **0.500** | **0.000** | **0.525** |
| **Multi-Context**| *What datasets evaluate summarisation capabilities?*| **0.000** | **0.905** | **1.000** | **0.333** | **0.430** |

> 💡 **Architectural Insight:** While standard vector RAG pipelines achieve **100% precision on single-fact queries**, they experience **0.00 faithfulness on multi-context reasoning queries** due to missing background chunk parameters. This empirically proves the necessity of **Hybrid Retrieval (Dense + Sparse)** and **Cross-Encoder Reranking**.

---

## 📂 Repository Structure

```
rag-eval-studio/
├── RAG_Langchain_Ragas.ipynb    # End-to-end interactive evaluation notebook
├── setup.py                     # Python package distribution metadata
├── requirements.txt             # Environment dependency specifications
├── README.md                    # System documentation & evaluation findings
├── .gitignore                   # Version control exclusion rules
└── evaluation/
    ├── testset.csv              # Synthetic evaluation benchmark dataset
    └── results.csv              # Detailed RAGAS quantitative metric outputs
```

---

## 🛠️ Installation & Quickstart

### Prerequisites
- Python 3.9 or higher
- NVIDIA GPU with 12GB+ VRAM (recommended for local Hugging Face LLM inference, e.g. Google Colab T4/A100)
- OpenAI API Key (required for RAGAS evaluation runner)

### Step 1: Environment Setup
```bash
# Clone repository
git clone https://github.com/nachiket0987/rag-eval-studio.git
cd rag-eval-studio

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt
pip install -e .
```

### Step 2: Configure Credentials
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=sk-proj-your_openai_api_key_here
HUGGINGFACEHUB_API_TOKEN=hf_your_huggingface_token_here
```

### Step 3: Run Interactive Benchmark
Launch the evaluation notebook:
```bash
jupyter notebook RAG_Langchain_Ragas.ipynb
```

---

## 🗺️ Roadmap & Future Enhancements

- [ ] **Hybrid Search Engine:** Integrate `BM25` sparse search with `FAISS` dense vector search using Reciprocal Rank Fusion (RRF).
- [ ] **Cross-Encoder Reranker:** Add `BAAI/bge-reranker-base` to re-score top-$k$ retrieved context passages.
- [ ] **Interactive Web UI:** Build a standalone **Streamlit Dashboard** for real-time RAG evaluation.
- [ ] **FastAPI Endpoint:** Expose RESTful API endpoints (`/ingest`, `/query`, `/evaluate`) for enterprise microservice integration.
- [ ] **Automated CI/CD:** Set up GitHub Actions for continuous evaluation testing on dataset changes.

---

## 👨‍💻 Author & Contact

**Nachiket Gadilohar**  
*AI Engineer & LLM Systems Architect*

- **GitHub:** [@nachiket0987](https://github.com/nachiket0987)
- **Email:** [nachiketlohar0306@gmail.com](mailto:nachiketlohar0306@gmail.com)
- **LinkedIn:** [linkedin.com/in/nachiket-gadilohar-profile/](https://linkedin.com/in/nachiket-gadilohar-profile/)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
