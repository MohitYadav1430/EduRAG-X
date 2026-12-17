<p align="center">
  <img src="assets/banner.png" alt="EduRAG-X Banner" width="100%">
</p>

<p align="center">
  <a href="https://edurag-x-unaytubqrmlkxpwijnjdte.streamlit.app/">
    <img src="https://img.shields.io/badge/LIVE_DEMO-Open_Application-success?style=for-the-badge" alt="Live Demo">
  </a>
  <a href="https://github.com/MohitYadav1430/EduRAG-X">
    <img src="https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github" alt="GitHub">
  </a>
</p>

# EduRAG-X

### An Evidence-Aware Hybrid RAG System with Adaptive Academic Learning

EduRAG-X is an AI-powered academic teaching and research assistant that combines Hybrid Retrieval-Augmented Generation (RAG), evidence verification, and learner-aware adaptive teaching.

It retrieves information from uploaded PDF documents, generates evidence-grounded responses, validates citations, and tracks learner performance to identify knowledge gaps and recommend appropriate learning strategies.

The goal is to make document-based academic learning more traceable, personalized, and evidence-aware.

## Application Preview

<p align="center">
  <img src="assets/screenshots/homepage.png" alt="EduRAG-X Homepage" width="90%">
</p>

## Live Application

Try the deployed application:

**[Launch EduRAG-X](https://edurag-x-unaytubqrmlkxpwijnjdte.streamlit.app/)**

## Key Features

### 1. Document-Based RAG

- PDF ingestion and text extraction using PyMuPDF.
- Fixed-size text chunking with configurable overlap.
- Gemini-based document embeddings.
- FAISS vector storage and semantic retrieval.

### 2. Hybrid Information Retrieval

- Semantic retrieval using vector similarity.
- BM25-based keyword retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Evidence relevance filtering.

### 3. Evidence-Aware Answer Generation

- Answers grounded in retrieved document evidence.
- Source and page reference validation.
- Claim-level evidence verification.
- Evidence classification as SUPPORTED, UNSUPPORTED, or UNCERTAIN.

### 4. Adaptive Academic Learning

- Learner knowledge profiling.
- Topic-wise performance tracking.
- Adaptive quiz generation.
- Assessment and cumulative score tracking.
- Learning gap detection.
- Adaptive teaching strategies.
- Personalized learning path recommendations.

### 5. Additional Capabilities

- General AI conversations beyond uploaded documents.
- Different learning modes.
- Document processing history.
- Interactive Streamlit interface.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | Google Gemini API |
| Embedding Model | gemini-embedding-2 |
| Generation Model | gemini-3.6-flash |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Hybrid Ranking | Reciprocal Rank Fusion |
| PDF Processing | PyMuPDF |
| Numerical Computing | NumPy |
| Testing Framework | Pytest |

## System Architecture

### 1. Document Retrieval and Evidence Pipeline

1. User uploads academic PDF documents.
2. PyMuPDF extracts document text and metadata.
3. TextChunker divides extracted text into manageable chunks.
4. Gemini generates document embeddings.
5. FAISS stores and indexes document vectors.
6. Semantic and BM25 retrievers independently retrieve relevant chunks.
7. HybridRetriever combines retrieval results using Reciprocal Rank Fusion.
8. Evidence relevance filtering selects relevant content.
9. Gemini generates an evidence-grounded response.
10. Citation validation and evidence verification evaluate the generated answer.

### 2. Adaptive Learning Pipeline

1. Learner interacts with the academic teaching assistant.
2. The system generates topic-based assessment questions.
3. The learner submits answers.
4. AssessmentEngine evaluates submitted answers.
5. LearnerProfile updates cumulative topic-wise performance.
6. LearningGapDetector identifies topics requiring improvement.
7. AdaptiveTeachingEngine selects an appropriate teaching strategy.
8. LearningPathRecommender generates a prioritized learning path.

## Project Structure

```text
EduRAG-X/
│
├── app.py
├── requirements.txt
├── pytest.ini
├── .env.example
│
├── src/
│   └── edurag_x/
│       ├── config/
│       ├── ingestion/
│       ├── learner/
│       ├── llm/
│       ├── rag/
│       ├── research/
│       └── storage/
│
├── tests/
├── scripts/
├── docs/
├── assets/
│   └── screenshots/
│
└── data/
    └── sample_documents/
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/MohitYadav1430/EduRAG-X.git
cd EduRAG-X
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root directory.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never upload your actual API key or `.env` file to GitHub.

## Run the Application

```bash
streamlit run app.py
```

The application will be available at the local Streamlit URL displayed in the terminal.

## Testing

EduRAG-X uses Pytest for automated testing.

Run the complete test suite:

```bash
python -m pytest -v
```

### Latest Verified Test Results

| Metric | Result |
|---|---:|
| Total Tests | 204 |
| Passed | 204 |
| Failed | 0 |

These results represent the latest verified local test run.

## Preliminary Retrieval Evaluation

Initial retrieval experiments were conducted using:

- 2 synthetic DBMS PDF documents.
- 8 indexed text chunks.
- 5 manually prepared queries.
- 4 relevant queries.
- 1 unrelated query.

### Semantic vs BM25 vs Hybrid Retrieval

| Metric | Semantic | BM25 | Hybrid |
|---|---:|---:|---:|
| Precision@3 | 0.4167 | 0.3333 | 0.4167 |
| Recall@3 | 1.0000 | 0.8750 | 1.0000 |
| MRR | 0.8750 | 0.8750 | 0.8750 |
| Retrieval Time (s) | 0.6506 | 0.0008 | 0.6335 |

### Key Observations

- Semantic and Hybrid retrieval achieved identical effectiveness metrics in this experiment.
- BM25 demonstrated lower retrieval time but slightly lower recall.
- Hybrid retrieval did not demonstrate a measurable effectiveness improvement over semantic retrieval.
- All three retrieval methods returned results for the unrelated query.

### Similarity Threshold Evaluation

| Threshold | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|
| None | 0.4167 | 1.0000 | 0.8750 |
| 0.50 | 0.4167 | 1.0000 | 0.8750 |
| 0.60 | 0.4167 | 1.0000 | 0.8750 |
| 0.70 | 0.3333 | 0.8750 | 0.8750 |

At threshold 0.60, the unrelated query returned no chunks while the observed relevant-query recall remained unchanged.

**Evaluation limitation:** These experiments use a small synthetic dataset and manually prepared relevance labels. The results are preliminary and do not establish general performance improvements.

Detailed experimental documentation and result files are available in the `docs/` directory.

## Development Status

### Implemented

- PDF ingestion and processing.
- Text chunking.
- Gemini embeddings.
- FAISS vector storage.
- Semantic retrieval.
- BM25 keyword retrieval.
- Hybrid retrieval using RRF.
- Evidence relevance filtering.
- Citation validation.
- Claim-level evidence verification.
- General AI assistant.
- Streamlit interface.
- Processing history.
- Adaptive quiz generation.
- Learner knowledge profiling.
- Cumulative performance tracking.
- Learning gap detection.
- Adaptive teaching strategies.
- Personalized learning path recommendations.
- Automated test suite.

## Current Limitations

- Retrieval evaluation is based on a small synthetic dataset.
- Ground-truth relevance labels are manually prepared.
- Evidence verification depends on Gemini model judgments.
- Citation validation does not guarantee complete semantic correctness.
- Large-scale academic evaluation is still pending.
- Adaptive learning strategies require broader learner evaluation.

## Future Scope

- Evaluate retrieval using larger and more diverse academic datasets.
- Improve semantic and hybrid retrieval effectiveness.
- Investigate adaptive similarity threshold selection.
- Expand learner knowledge modeling.
- Improve misconception and learning gap detection.
- Evaluate personalized learning outcomes.
- Conduct reproducible experiments across multiple academic subjects.
- Prepare the system for research publication.

## Security

- Keep API keys private.
- Never commit `.env` files.
- Do not upload personal or confidential academic documents.
- Keep runtime data and learner profiles out of version control.
- Use `.env.example` for environment variable documentation.

## Author

**Mohit Yadav**

B.Tech – Computer Science and Engineering

GitHub: [MohitYadav1430](https://github.com/MohitYadav1430)

---

<p align="center">
  <strong>EduRAG-X</strong><br>
  Building a more evidence-aware and adaptive academic learning experience.
</p>
