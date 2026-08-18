from setuptools import setup, find_packages

setup(
    name="rag-eval-studio",
    version="1.0.0",
    description="Enterprise RAG Evaluation & Hallucination Benchmarking Suite using LangChain, FAISS, and RAGAS",
    author="Nachiket Gadilohar",
    author_email="nachiketlohar0306@gmail.com",
    url="https://github.com/nachiket0987/rag-eval-studio",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "langchain>=0.1.0",
        "langchain-community>=0.0.10",
        "ragas>=0.1.0",
        "faiss-cpu>=1.7.4",
        "huggingface-hub>=0.20.0",
        "transformers>=4.36.0",
        "torch>=2.0.0",
        "pandas>=2.0.0",
        "openai>=1.6.0",
        "datasets>=2.16.0",
        "bs4>=4.12.0",
        "sentence-transformers>=2.2.2"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
