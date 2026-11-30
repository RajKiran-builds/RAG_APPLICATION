# RAG Application – Hybrid Retrieval-Augmented Generation

An intelligent PDF Question Answering System built using **Retrieval-Augmented Generation (RAG)**, combining semantic search and keyword-based retrieval to generate contextually relevant answers from uploaded PDF documents.

The application integrates LangChain, FAISS, BM25, Hugging Face Sentence Transformers, and Groq LLMs to implement a hybrid retrieval pipeline with contextual query rewriting and interactive source-document visualization.

## Key Features

- **PDF Document Ingestion:** Upload and process multiple PDF documents dynamically.
- **Recursive Character Chunking:** Splits documents into manageable chunks while maintaining contextual overlap.
- **Vector Embeddings:** Generates semantic embeddings using Hugging Face Sentence Transformers.
- **Semantic Search:** Uses FAISS for similarity-based document retrieval.
- **Keyword Retrieval:** Implements BM25 for lexical and keyword-based document search.
- **Hybrid Retrieval:** Combines semantic and keyword retrieval results using Reciprocal Rank Fusion (RRF).
- **Contextual Query Rewriting:** Uses Groq LLMs to transform conversational questions into self-contained retrieval queries.
- **Context-Aware Answer Generation:** Generates responses using retrieved document context and conversation history.
- **Source Attribution:** Identifies the original PDF documents and page numbers used for answer generation.
- **Interactive PDF Viewer:** Displays retrieved source pages directly within the Streamlit interface.
- **Duplicate Detection:** Uses SHA-256 hashing to identify previously processed documents.
- **Retrieval Configuration:** Allows users to configure the number of retrieved document chunks.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| RAG Framework | LangChain |
| LLM Integration | Groq API |
| Language Model | GPT-OSS-120B |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Framework | Sentence Transformers |
| Vector Store | FAISS |
| Keyword Retrieval | BM25 |
| Rank Fusion | Reciprocal Rank Fusion |
| Document Processing | PyPDF |
| PDF Rendering | PyMuPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Environment Management | Python-dotenv |

## System Architecture

The application follows a Hybrid Retrieval-Augmented Generation architecture.

### 1. Document Ingestion

- Accepts multiple PDF documents through the Streamlit interface.
- Extracts document content and page-level metadata using PyPDFLoader.
- Generates SHA-256 hashes for duplicate document detection.
- Associates document identifiers, filenames, and PDF paths with extracted pages.

### 2. Document Chunking

Uses LangChain's `RecursiveCharacterTextSplitter` to divide extracted document content into smaller chunks.

Configuration:

- Chunk Size: 1000 characters
- Chunk Overlap: 200 characters

The splitter uses hierarchical separators to preserve meaningful text boundaries wherever possible.

### 3. Vector Embedding Generation

Uses the Hugging Face embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

The extracted document chunks are converted into numerical vector representations.

These embeddings capture semantic relationships between textual content and enable similarity-based retrieval.

### 4. Hybrid Retrieval

The application combines two retrieval approaches.

**Semantic Retrieval – FAISS**

- Generates vector representations of user queries.
- Performs similarity search against indexed document embeddings.
- Retrieves semantically relevant document chunks.

**Keyword Retrieval – BM25**

- Tokenizes document chunks.
- Calculates keyword relevance scores.
- Retrieves documents based on lexical matching.

**Reciprocal Rank Fusion (RRF)**

Combines the ranked results from FAISS and BM25.

The implemented scoring formula is:

`RRF Score(d) = Σ 1 / (k + rank(d))`

Where:
- `d` represents a document chunk.
- `rank(d)` represents its position in a retrieval result.
- `k` is a ranking constant set to 60.

The fused results are sorted to identify the most relevant chunks.

### 5. Contextual Query Rewriting

Uses a Groq-hosted language model to rewrite conversational queries into self-contained search queries.

The rewriting process:
- Analyzes recent conversation history.
- Resolves contextual references.
- Expands technical abbreviations when appropriate.
- Preserves important keywords.
- Generates an optimized query without changing its original meaning.

Query rewriting is applied when conversation history is available.

### 6. Context-Aware Answer Generation

The retrieved document chunks are passed to the Groq LLM along with the original question and recent conversation history.

The language model generates answers grounded in the retrieved document context.

The generation process is designed to minimize unsupported responses and provide clear explanations.

### 7. Source Visualization

The application provides an interactive source viewer.

- Displays retrieved document filenames.
- Identifies relevant PDF page numbers.
- Shows retrieved text content.
- Renders original PDF pages using PyMuPDF.
- Allows users to navigate between retrieved source pages.

## Application Workflow

```text
          PDF Document Upload
                   |
                   v
          Document Ingestion
                   |
                   v
          Text Extraction
                   |
                   v
          Duplicate Detection
                   |
                   v
          Recursive Chunking
                   |
                   v
          Vector Embeddings
                   |
                   v
             FAISS Index
                   |
                   v
             BM25 Index
                   |
                   v
             User Query
                   |
                   v
          Contextual Query
              Rewriting
                   |
                   v
          Hybrid Retrieval
                   |
          +--------+--------+
          |                 |
          v                 v
      FAISS Search       BM25 Search
          |                 |
          +--------+--------+
                   |
                   v
        Reciprocal Rank Fusion
                   |
                   v
         Relevant Document Chunks
                   |
                   v
          Groq LLM Processing
                   |
                   v
           Answer Generation
                   |
                   v
          Answer + Source Pages
```

## Project Structure

```text
rag_application/
│
├── app.py
│
├── rag_pipeline.py
│
├── requirements.txt
│
├── .env
│
├── .gitignore
│
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or higher
- Git
- Groq API Key

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/rag_application.git
```

### 2. Navigate to the Project Directory

```bash
cd rag_application
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Replace the placeholder with your actual Groq API key.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Usage

1. Launch the Streamlit application.
2. Upload one or more PDF documents.
3. Click **Process Documents**.
4. Wait for document extraction, chunking, and embedding generation.
5. Enter a question related to the uploaded documents.
6. The application rewrites conversational queries when chat history is available.
7. Hybrid retrieval combines FAISS and BM25 results.
8. The Groq LLM generates an answer using the retrieved context.
9. Explore the retrieved sources and original PDF pages through the interactive viewer.

## Configuration

| Parameter | Default Value | Description |
|---|---:|---|
| Chunk Size | 1000 | Maximum chunk size |
| Chunk Overlap | 200 | Overlapping characters between chunks |
| Top-K | 4 | Number of final retrieved chunks |
| RRF Constant | 60 | Reciprocal Rank Fusion ranking constant |
| Temperature | 0.2 | Controls LLM response generation |
| Embedding Device | CPU | Embedding computation device |

## Limitations

- Currently supports PDF document ingestion.
- Scanned PDFs without extractable text require OCR, which is not implemented.
- Vector indexes and uploaded PDFs are maintained within temporary application sessions.
- A Groq API key and internet connectivity are required for LLM inference.
- Embedding generation is performed locally using CPU execution.

## Future Enhancements

- Support for DOCX, XLSX, CSV, PPTX, and TXT documents.
- OCR integration for scanned documents.
- Persistent vector database storage.
- Cross-encoder-based reranking.
- Query decomposition for complex multi-part questions.
- Advanced metadata filtering.
- Multimodal document retrieval.
- Deployment and scalable application architecture.

## License

This project is available for educational and research purposes. Add an appropriate open-source license before permitting reuse and redistribution.

---

**Developed using Python, LangChain, FAISS, BM25, Hugging Face Sentence Transformers, Groq, and Streamlit.**
