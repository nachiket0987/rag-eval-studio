# ⚡ RAG-Eval-Studio: Enterprise RAG Evaluation & Hallucination Benchmarking Suite

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-00599C?style=for-the-badge&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![RAGAS](https://img.shields.io/badge/RAGAS-Evaluation-FF6F61?style=for-the-badge)](https://github.com/explodinggradients/ragas)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

**RAG-Eval-Studio** is an enterprise-grade Retrieval-Augmented Generation (RAG) framework and evaluation engine. It integrates **LangChain**, **FAISS**, and **RAGAS** to benchmark open-source Large Language Models (LLMs) against complex factual datasets, specifically measuring **hallucination rates**, **context precision**, and **semantic answer correctness**.

---

## 🌟 Key Features

- 🎯 **Automated Hallucination Detection:** Quantifies factual consistency and hallucinations across open-source LLMs (`LLaMA2-7B`, `Falcon-7B`).
- ⚡ **High-Performance Vector Indexing:** Utilizes **FAISS** in-memory vector database paired with **BAAI/bge-large-en-v1.5** embeddings for semantic similarity scoring.
- 📊 **Multi-Metric RAGAS Assessment:** Evaluates end-to-end performance across 5 key dimensions:
  - **Faithfulness** (Hallucination score)
  - **Answer Relevancy** (Prompt-response fit)
  - **Context Precision** (Signal-to-noise ratio in retrieval)
  - **Context Recall** (Coverage of ground-truth knowledge)
  - **Answer Correctness** (Semantic accuracy against ground-truth)
- 🧪 **Synthetic Testset Generation:** Automatically synthesizes multi-type evaluation benchmarks (**Simple**, **Reasoning**, and **Multi-Context** questions).
- 🛠️ **Production Ready Modular Architecture:** Fully expandable for enterprise multi-document ingestion and custom LLM evaluation pipelines.

---

## 🏗️ Architecture & Workflow

```
┌────────────────────────┐      ┌─────────────────────────┐      ┌─────────────────────────┐
│ Web Base Data Ingestion│ ───► │  Recursive Text Splitter│ ───► │ BAAI BGE Vector Embed   │
└────────────────────────┘      └─────────────────────────┘      └─────────────────────────┘
                                                                              │
                                                                              ▼
┌────────────────────────┐      ┌─────────────────────────┐      ┌─────────────────────────┐
│  RAGAS Metrics Report  │ ◄─── │ RetrievalQA LLM Pipeline│ ◄─── │   FAISS Vector Store    │
└────────────────────────┘      └─────────────────────────┘      └─────────────────────────┘
```

1. **Ingestion & Preprocessing:** Extracts unstructured text from target domains via LangChain `WebBaseLoader`.
2. **Chunking & Embedding:** Chunks content into overlapping passages using `RecursiveCharacterTextSplitter` and embeds them via `BAAI/bge-large-en-v1.5`.
3. **Retrieval & Generation:** Performs cosine similarity retrieval in FAISS to construct prompt context for local or API-hosted open-source LLMs (`HuggingFacePipeline`).
4. **Evaluation Engine:** Generates synthetic benchmark datasets and calculates automated quantitative scores using `RAGAS`.

---

## 📈 Evaluation Benchmarks & Findings

Evaluated against the **HuggingFace Hallucinations Leaderboard** benchmark dataset:

### 1. Retrieval Similarity Benchmark
- **L2 Distance Score (`similarity_search_with_score`):** `0.4172` (Top 1), `0.4244` (Top 2), `0.4498` (Top 3)
- **Relevance Score (`similarity_search_with_relevance_scores`):** `0.7050` (Normalized similarity score)

### 2. RAGAS Multi-Metric Benchmark Table

| Question Type | Question Prompt | Faithfulness | Answer Relevancy | Context Recall | Context Precision | Answer Correctness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Simple QA 1** | *HaluEval tasks & examples* | **1.000** | **0.941** | **1.000** | **1.000** | **0.613** |
| **Simple QA 2** | *IFEval task evaluation* | **1.000** | **0.935** | **1.000** | **1.000** | **0.656** |
| **Reasoning** | *Best models in IFEval & sizes* | **0.000** | **0.886** | **0.500** | **0.000** | **0.525** |
| **Multi-Context**| *Summarisation datasets in leaderboard*| **0.000** | **0.905** | **1.000** | **0.333** | **0.430** |

> 📌 **Key Insight:** Standard RAG pipelines perform perfectly (100% score) on direct factual lookups, but experience hallucination spikes (0.00 faithfulness) on complex multi-context reasoning queries. This demonstrates the critical necessity of **Hybrid Search (Dense + Sparse)** and **Reranking Models (`bge-reranker`)**.

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.9+
- GPU runtime (recommended for local Hugging Face LLM inference, e.g., Google Colab T4 / A100)
- OpenAI API Key (required for RAGAS synthetic test set generation and evaluation scoring)

### Quickstart

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/nachiket0987/rag-eval-studio.git
   cd rag-eval-studio
   ```

2. **Create Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   pip install -e .
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
   ```

4. **Run Evaluation Suite:**
   Open and execute the interactive Jupyter Notebook:
   ```bash
   jupyter notebook RAG_Langchain_Ragas.ipynb
   ```

---

## 🚀 Deployment Steps

### Option A: Interactive Colab Execution
Upload `RAG_Langchain_Ragas.ipynb` directly to Google Colab, select GPU hardware accelerator (T4/V100), and execute cells sequentially.

### Option B: Local / Containerized Deployment
Build and run via Docker (optional):
```bash
docker build -t rag-eval-studio .
docker run -p 8888:8888 --gpus all -e OPENAI_API_KEY=$OPENAI_API_KEY rag-eval-studio
```

---

## 👨‍💻 Author & Contact

**Nachiket Gadilohar**  
*AI Engineer & LLM Systems Architect*

- **GitHub:** [@nachiket0987](https://github.com/nachiket0987)
- **Email:** [nachiketlohar0306@gmail.com](mailto:nachiketlohar0306@gmail.com)
- **LinkedIn:** [Nachiket Gadilohar Profile](https://linkedin.com/in/nachiket-gadilohar-profile/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more details.
