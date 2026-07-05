# ResAI - AI Research Paper Semantic Search & Summarization System

A command-line AI application that enables semantic search across Machine Learning research papers using transformer embeddings and vector similarity search. The system retrieves the most relevant papers based on semantic meaning instead of keyword matching, generates concise AI-powered summaries, and extracts important technical keywords directly from the terminal.

---

# Table of Contents

- Project Overview
- Problem Statement
- Features
- Technologies Used
- Dataset
- System Architecture
- Machine Learning Pipeline
- Project Structure
- Installation
- Usage
- Sample Output
- Algorithms Used
- Why These Models?
- Performance
- Future Improvements
- License

---

# Project Overview

Traditional research paper search engines rely heavily on keyword matching, which often fails to retrieve papers with similar concepts expressed using different terminology.

This project solves that problem using **Semantic Search** powered by transformer-based sentence embeddings. Instead of matching exact words, the system understands the meaning of the user's query and retrieves the most relevant research papers.

After retrieving relevant papers, the application can:

- Generate AI-powered summaries
- Extract important technical keywords
- Display similarity scores
- Allow interactive paper exploration through a terminal interface

The entire application runs from the command line and demonstrates modern Natural Language Processing (NLP), Semantic Search, Vector Databases, and Transformer-based Text Summarization.

---

# Problem Statement

Researchers and students often spend significant time searching through thousands of research papers to find relevant literature. Traditional keyword-based search methods frequently miss valuable papers because they depend on exact word matching rather than understanding the context.

This project addresses this challenge by implementing semantic search using transformer embeddings, allowing users to discover relevant research papers based on their meaning instead of specific keywords.

---

# Features

## Semantic Research Paper Search

- Meaning-based paper retrieval
- Understands natural language queries
- More accurate than keyword search

---

## Fast Vector Search

- Uses FAISS for efficient similarity search
- Retrieves Top-K most relevant papers within milliseconds
- Optimized vector indexing

---

## AI-Powered Summarization

- Generates concise summaries using Facebook BART
- Makes lengthy research abstracts easier to understand

---

## Keyword Extraction

Automatically extracts important technical keywords using KeyBERT.

---

## Cached Embeddings

Embeddings are generated only once and stored locally as:

```
paper_embeddings.npy
```

Future searches reuse the cached embeddings for significantly faster startup.

---

## Cached FAISS Index

The FAISS index is also stored locally:

```
paper_faiss.index
```

avoiding unnecessary rebuilding.

---

## Interactive Command-Line Interface

Users can:

- Search papers
- View similarity scores
- Read abstracts
- Select papers
- Generate summaries
- Extract keywords
- Perform multiple searches without restarting the application

---

# Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Computation |
| Hugging Face Datasets | Dataset Loading |
| Sentence Transformers | Semantic Embeddings |
| FAISS | Vector Similarity Search |
| Transformers | BART Summarization |
| KeyBERT | Keyword Extraction |
| Scikit-learn | Cosine Similarity |

---

# Dataset

This project uses the **ML-ArXiv Papers Dataset** from Hugging Face.

Dataset contains:

- Research Paper Titles
- Research Paper Abstracts

To improve performance, the project indexes the first **15,000 research papers**.

---

# System Architecture

```
                    User Query
                         │
                         ▼
          Sentence Transformer
         (all-MiniLM-L6-v2)
                         │
                         ▼
              Query Embedding
                         │
                         ▼
                FAISS Index Search
                         │
                         ▼
          Top-K Similar Research Papers
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
   BART Summarizer                 KeyBERT
          ▼                             ▼
   AI Summary                 Technical Keywords
                         │
                         ▼
                 Terminal Output
```

---

# Machine Learning Pipeline

### Step 1 — Dataset Loading

Load the ML-ArXiv dataset using Hugging Face Datasets.



### Step 2 — Data Preprocessing

- Select title and abstract
- Remove newline characters
- Merge title and abstract into a single text field



### Step 3 — Embedding Generation

Generate semantic embeddings using

```
all-MiniLM-L6-v2
```



### Step 4 — Embedding Caching

Store embeddings as

```
paper_embeddings.npy
```


### Step 5 — Build FAISS Index

Create a vector database using

```
IndexFlatIP
```



### Step 6 — User Search

Convert the user query into an embedding.



### Step 7 — Semantic Search

Retrieve Top-K similar papers using FAISS.



### Step 8 — Summarization

Generate AI summaries using

```
facebook/bart-large-cnn
```



### Step 9 — Keyword Extraction

Extract important technical keywords using KeyBERT.



### Step 10 — Display Results

Show

- Similarity Score
- Paper Title
- Abstract
- Summary
- Keywords

---

# Project Structure

```
ai-research-paper-search/
├── main.py                  # CLI interface & user interaction loop
├── search.py                # Semantic search & similarity calculations
├── embeddings.py            # Embedding generation & caching layer
├── summarizer.py            
├── keywords.py              # Keyphrase extraction engine (KeyBERT → Frequencyanalysis)
├── utils.py                 # Dataset loading & text processing utilities
├── config.py                # Centralized configuration & constants
├── test_pipeline.py         # Comprehensive unit test suite
└── requirements.txt         # Python dependencies
data/
├── papers.json          
├── embeddings_cache.npy 
└── README.md  
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/19-mohityadav/ResAI.git
```

Move into the project directory

```bash
cd AI-Research-Paper-Search
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python main.py
```

---

# Usage

Launch the application:

```bash
python main.py
```

Enter a search query:

```
Deep Learning for Medical Imaging
```

The system retrieves the Top-K most relevant research papers.

Choose a paper to generate:

- AI Summary
- Technical Keywords

Search again or exit the application.

---

# Sample Output

```
=========================================
 AI Research Paper Semantic Search
=========================================

Enter your search query:

> Deep Learning for Medical Image Analysis

Top 5 Matching Papers

1. Medical Image Segmentation Using CNN
   Similarity Score : 0.93

2. Deep Learning for MRI Analysis
   Similarity Score : 0.91

Enter paper number to summarize:

> 1

Summary

This paper presents a deep learning framework for medical image segmentation...

Keywords

Medical Imaging
CNN
Segmentation
Deep Learning
```

---

# Algorithms Used

| Algorithm | Purpose |
|-----------|---------|
| Sentence Transformers | Semantic text embeddings |
| FAISS | Fast vector similarity search |
| Cosine Similarity | Ranking retrieved papers |
| Facebook BART | AI abstractive summarization |
| KeyBERT | Keyword extraction |

---

# Why These Models?

### Sentence Transformers (all-MiniLM-L6-v2)

- Lightweight
- Fast inference
- Excellent semantic understanding
- Produces high-quality sentence embeddings

---

### FAISS

- Extremely fast vector search
- Scales to millions of vectors
- Optimized for similarity retrieval

---

### Facebook BART

- Generates abstractive summaries
- Produces fluent and readable text
- Well-suited for research abstracts

---

### KeyBERT

- Transformer-based keyword extraction
- Identifies meaningful technical phrases
- Requires no additional model training

---

# Performance

| Metric | Value |
|---------|-------|
| Dataset | 15,000 Papers |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Size | 384 Dimensions |
| Vector Database | FAISS IndexFlatIP |
| Search Method | Cosine Similarity |
| Embedding Cache | paper_embeddings.npy |
| Index Cache | paper_faiss.index |

---

# Future Improvements

- PDF upload and semantic analysis
- Research paper recommendation system
- Citation generation (APA, IEEE, BibTeX)
- Research paper comparison
- Search filters (author, year, topic)
- Export summaries to PDF
- AI chatbot for research papers (RAG)
- Research trend visualization
- Multi-language support

---

# License

This project is developed for educational and research purposes.

Feel free to use, modify, and extend it for learning, academic work, and personal projects.

---

# Author

**Mohit Yadav**

If you found this project useful, consider giving it a ⭐ on GitHub.