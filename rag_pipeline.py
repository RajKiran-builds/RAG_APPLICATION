import os
import re
import uuid
import hashlib
import shutil
import tempfile
import atexit

from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from rank_bm25 import BM25Okapi


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

LLM_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


class RAGPipeline:

    def __init__(
        self,
        chunk_size=1000,
        chunk_overlap=200,
        top_k=4
    ):

        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing. "
                "Check your .env file."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        self.session_dir = Path(
            tempfile.mkdtemp(
                prefix="local_rag_session_"
            )
        )

        self.pdf_dir = self.session_dir / "uploaded_pdfs"

        self.pdf_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={
                "device": "cpu"
            },
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

        self.llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model=LLM_MODEL,
            temperature=0.2
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

        self.vectorstore = None
    

        self.documents = []

        self.bm25 = None

        self.processed_hashes = set()

        atexit.register(self.cleanup)

    # ------------------------------------------
    # PDF PROCESSING
    # ------------------------------------------

    def process_pdf(self, uploaded_file):

        pdf_bytes = uploaded_file.getvalue()

        if not pdf_bytes:
            raise ValueError(
                "Uploaded PDF is empty."
            )

        file_hash = hashlib.sha256(
            pdf_bytes
        ).hexdigest()

        original_name = Path(
            uploaded_file.name
        ).name

        safe_name = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            original_name
        )

        document_id = uuid.uuid4().hex

        pdf_path = self.pdf_dir / (
            f"{document_id}_{safe_name}"
        )

        with open(pdf_path, "wb") as file:
            file.write(pdf_bytes)

        try:

            loader = PyPDFLoader(
                str(pdf_path)
            )

            pages = loader.load()

            if not pages:
                raise ValueError(
                    "No pages found in PDF."
                )

            for page in pages:

                page.metadata["source"] = original_name

                page.metadata["doc_id"] = document_id

                page.metadata["pdf_path"] = str(
                    pdf_path.resolve()
                )

                page.metadata["file_hash"] = file_hash

            return pages, file_hash, pdf_path

        except Exception:

            if pdf_path.exists():
                pdf_path.unlink()

            raise

    # ------------------------------------------
    # DOCUMENT CHUNKING
    # ------------------------------------------

    def split_documents(self, documents):

        chunks = self.text_splitter.split_documents(
            documents
        )

        for chunk in chunks:

            chunk.metadata["chunk_id"] = uuid.uuid4().hex

        return chunks

    # ------------------------------------------
    # BM25 INDEX
    # ------------------------------------------

    def build_bm25(self):

        if not self.documents:

            self.bm25 = None

            return

        tokenized_documents = [

            re.findall(
                r"\w+",
                doc.page_content.lower()
            )

            for doc in self.documents

        ]

        self.bm25 = BM25Okapi(
            tokenized_documents
        )

    # ------------------------------------------
    # VECTOR DATABASE
    # ------------------------------------------

    def create_vectorstore(self, chunks):

        if not chunks:
            return 0

        if self.vectorstore is None:

            self.vectorstore = FAISS.from_documents(
                chunks,
                self.embeddings
            )

        else:

            self.vectorstore.add_documents(
                chunks
            )

        self.documents.extend(chunks)

        self.build_bm25()

        return len(chunks)

    # ------------------------------------------
    # DOCUMENT INGESTION
    # ------------------------------------------

    def ingest_documents(self, uploaded_files):

        all_pages = []

        processed_hashes = []

        eerrors = []

        skipped = 0

        for uploaded_file in uploaded_files:

            pdf_path = None

            try:

                pdf_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    pdf_bytes
                ).hexdigest()

                if file_hash in self.processed_hashes:

                    skipped += 1

                    continue

                if file_hash in processed_hashes:

                    skipped += 1

                    continue

                pages, file_hash, pdf_path = self.process_pdf(
                    uploaded_file
                )

                readable_pages = [
                    page for page in pages
                    if page.page_content.strip()
                ]

                if not readable_pages:

                    raise ValueError(
                        "No extractable text found. "
                        "This PDF may require OCR."
                    )

                all_pages.extend(readable_pages)

                processed_hashes.append(
                    file_hash
                )

            except Exception as e:

                errors.append(
                    f"{uploaded_file.name}: {str(e)}"
                )

                if pdf_path and pdf_path.exists():
                    pdf_path.unlink()

        if not all_pages:

            return {
                "documents": 0,
                "chunks": 0,
                "skipped": skipped,
                "errors": errors
            }

        chunks = self.split_documents(
            all_pages
        )

        chunk_count = self.create_vectorstore(
            chunks
        )

        self.processed_hashes.update(
            processed_hashes
        )

        return {
            "documents": len(all_pages),
            "chunks": chunk_count,
            "skipped": skipped,
            "errors": errors
        }

    # ------------------------------------------
    # QUERY REWRITING
    # ------------------------------------------

    def rewrite_query(
        self,
        question,
        chat_history=None
    ):

        if not chat_history:
            return question

        history = "\n".join(

            [
                f"{message['role']}: {message['content']}"

                for message in chat_history[-6:]

                if message["role"] in [
                    "user",
                    "assistant"
                ]

            ]

        )

        prompt = f"""
You are a query rewriting assistant for a PDF RAG application.

Your task is to rewrite the current question into
a self-contained search query.

RULES:

1. Preserve the original meaning.
2. Use conversation history to resolve references.
3. Expand technical abbreviations when appropriate.
4. Preserve important technical keywords.
5. Do not invent information.
6. Do not answer the question.
7. Return only the rewritten query.

CONVERSATION HISTORY:

{history}

CURRENT QUESTION:

{question}

REWRITTEN QUERY:
"""

        response = self.llm.invoke(
            prompt
        )

        return response.content.strip()

    # ------------------------------------------
    # HYBRID RETRIEVAL
    # ------------------------------------------

    def retrieve_documents(self, question):

        if self.vectorstore is None:

            raise ValueError(
                "No documents are available. "
                "Upload and process a PDF first."
            )

        search_k = min(
            self.top_k * 3,
            len(self.documents)
        )

        vector_results = self.vectorstore.similarity_search(
            question,
            k=search_k
        )

        keyword_results = []

        if self.bm25 is not None:

            tokens = re.findall(
                r"\w+",
                question.lower()
            )

            scores = self.bm25.get_scores(
                tokens
            )

            ranked_indices = sorted(
                range(len(scores)),
                key=lambda index: scores[index],
                reverse=True
            )[:search_k]

            keyword_results = [

                self.documents[index]

                for index in ranked_indices

                if scores[index] > 0

            ]

        fused_scores = defaultdict(float)

        document_map = {}

        result_groups = [
            vector_results,
            keyword_results
        ]

        for results in result_groups:

            for rank, doc in enumerate(results):

                chunk_id = doc.metadata.get(
                    "chunk_id"
                )

                if not chunk_id:
                    continue

                fused_scores[chunk_id] += (
                    1.0 / (60 + rank + 1)
                )

                document_map[chunk_id] = doc

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        return [

            document_map[chunk_id]

            for chunk_id in ranked_ids[:self.top_k]

        ]

    # ------------------------------------------
    # ANSWER GENERATION
    # ------------------------------------------

    def generate_answer(
        self,
        question,
        retrieved_docs,
        chat_history=None
    ):

        context_parts = []

        for doc in retrieved_docs:

            page_number = (
                int(doc.metadata.get("page", 0)) + 1
            )

            context_parts.append(

                f"""
SOURCE: {doc.metadata.get('source', 'Unknown')}

PAGE: {page_number}

CONTENT:

{doc.page_content}
"""

            )

        context = "\n\n".join(
            context_parts
        )

        history = "\n".join(

            [

                f"{message['role']}: {message['content']}"

                for message in (chat_history or [])[-6:]

                if message["role"] in [
                    "user",
                    "assistant"
                ]

            ]

        )

        prompt = f"""
You are an intelligent PDF question-answering assistant.

Answer the user's question using the retrieved document context.

RULES:

RULES:

1. ALWAYS respond in English, regardless of the language
   used in the uploaded documents.
2. Translate relevant information from other languages
   into clear, natural English.
3. Use the supplied document context as the factual source.
4. Do not invent facts.
5. Use conversation history to understand the user's intent.
6. Conversation history is not evidence.
7. Explain technical concepts clearly.
8. When comparing concepts, examine evidence for both.
9. If information is missing, state that clearly.
10. Do not claim that something is absent from an entire
    document merely because it is absent from retrieved chunks.
11. Use tables when comparisons are appropriate.
12. Mention relevant page numbers when useful.

CONVERSATION HISTORY:

{history}

RETRIEVED DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

        response = self.llm.invoke(
            prompt
        )

        return response.content

    # ------------------------------------------
    # SOURCE METADATA
    # ------------------------------------------

    def build_sources(self, retrieved_docs):

        source_map = {}

        for doc in retrieved_docs:

            page_index = int(
                doc.metadata.get("page", 0)
            )

            page_number = page_index + 1

            document_id = doc.metadata.get(
                "doc_id",
                ""
            )

            source_key = (
                document_id,
                page_number
            )

            if source_key not in source_map:

                source_map[source_key] = {

                    "file": doc.metadata.get(
                        "source",
                        "Unknown"
                    ),

                    "page": page_number,

                    "page_index": page_index,

                    "doc_id": document_id,

                    "pdf_path": doc.metadata.get(
                        "pdf_path",
                        ""
                    ),

                    "content": []

                }

            source_map[source_key]["content"].append(
                doc.page_content
            )

        sources = []

        for source in source_map.values():

            source["content"] = "\n\n".join(
                source["content"]
            )

            sources.append(source)

        return sources

    # ------------------------------------------
    # MAIN QUESTION ANSWERING
    # ------------------------------------------

    def ask_question(
        self,
        question,
        chat_history=None
    ):

        if self.vectorstore is None:

            raise ValueError(
                "Please upload and process documents first."
            )

        rewritten_query = self.rewrite_query(
            question,
            chat_history
        )

        retrieved_docs = self.retrieve_documents(
            rewritten_query
        )

        if not retrieved_docs:

            return {

                "answer": (
                    "I could not find relevant information "
                    "in the uploaded documents."
                ),

                "sources": [],

                "rewritten_query": rewritten_query

            }

        answer = self.generate_answer(
            question,
            retrieved_docs,
            chat_history
        )

        sources = self.build_sources(
            retrieved_docs
        )

        return {

            "answer": answer,

            "sources": sources,

            "rewritten_query": rewritten_query

        }

    # ------------------------------------------
    # CLEAR KNOWLEDGE BASE
    # ------------------------------------------

    def clear_vectorstore(self):

        self.vectorstore = None

        self.documents = []

        self.bm25 = None

        self.processed_hashes.clear()

        if self.pdf_dir.exists():

            shutil.rmtree(
                self.pdf_dir
            )

        self.pdf_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    # ------------------------------------------
    # SESSION CLEANUP
    # ------------------------------------------

    def cleanup(self):

        if self.session_dir.exists():

            shutil.rmtree(
                self.session_dir,
                ignore_errors=True
            )
