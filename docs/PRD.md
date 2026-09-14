# Product Requirement Document (PRD) — RAG Eval Studio

**Project Name:** RAG Eval Studio  
**Project Description:** Enterprise RAG Evaluation & Hallucination Benchmarking Suite built with LangChain, FAISS, and RAGAS.  
**Author:** Nachiket Gadilohar  

---

## 1. Executive Summary
RAG Eval Studio is an automated evaluation and benchmarking framework for Retrieval-Augmented Generation (RAG) pipelines. It quantifies Faithfulness, Answer Relevance, Context Recall, and Context Precision using RAGAS metrics, providing interactive charts and regression alerts.

---

## 2. Core Features
1. **Automated RAGAS Benchmark Pipeline**: Computes Faithfulness, Answer Relevance, Context Recall, and Context Precision.
2. **Hallucination Detection Engine**: Identifies ungrounded LLM claims against gold-standard context documents.
3. **Streamlit Analytics Dashboard**: Displays score distributions, latency vs accuracy trade-offs, and failure drill-downs.
