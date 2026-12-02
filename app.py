import streamlit as st
import fitz

from pathlib import Path

from rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="Local RAG Application",
    page_icon="📄",
    layout="wide"
)


st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.source-title {
    font-size: 20px;
    font-weight: 600;
    margin-bottom: 15px;
}

.preview-title {
    font-size: 20px;
    font-weight: 600;
    margin-bottom: 12px;
}

div[data-testid="stButton"] button {
    border-radius: 9px;
    min-height: 43px;
    transition: all 0.2s ease;
}

div[data-testid="stButton"] button:hover {
    border-color: var(--primary-color);
}

div[data-testid="stImage"] img {
    border-radius: 6px;
}

div[data-testid="stExpander"] {
    border-radius: 8px;
}

.source-caption {
    font-size: 13px;
    opacity: 0.7;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# APPLICATION INITIALIZATION
# ==========================================

st.title("Local RAG - PDF Question Answering")

st.write(
    "Upload your PDF documents, ask questions "
    "and explore the original pages used as sources."
)


if "pipeline" not in st.session_state:

    try:

        with st.spinner("Initializing RAG application..."):

            st.session_state.pipeline = RAGPipeline()

    except Exception as e:

        st.error(f"Initialization Error: {str(e)}")

        st.stop()


if "messages" not in st.session_state:

    st.session_state.messages = []


if "processed_status" not in st.session_state:

    st.session_state.processed_status = None


pipeline = st.session_state.pipeline


# ==========================================
# PDF PAGE RENDERING
# ==========================================

def render_pdf_page(source):

    pdf_path = source.get("pdf_path")

    page_index = source.get("page_index")

    if not pdf_path:

        st.warning("PDF location is unavailable.")

        return

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():

        st.warning(
            "Original uploaded PDF is unavailable. "
            "Please upload and process the document again."
        )

        return

    try:

        with fitz.open(str(pdf_path)) as pdf:

            if page_index is None:

                page_index = int(source["page"]) - 1

            page_index = int(page_index)

            if page_index < 0 or page_index >= len(pdf):

                st.error("Requested PDF page does not exist.")

                return

            page = pdf.load_page(page_index)

            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(1.5, 1.5),
                alpha=False
            )

            image_bytes = pixmap.tobytes("png")

            st.image(
                image_bytes,
                use_container_width=True
            )

    except Exception as e:

        st.error(
            f"PDF Rendering Error: {str(e)}"
        )


# ==========================================
# INTERACTIVE SOURCE VIEWER
# ==========================================

@st.fragment
def render_source_viewer(sources, message_index):

    if not sources:

        st.info("No source pages were retrieved.")

        return

    selection_key = f"selected_source_{message_index}"

    if selection_key not in st.session_state:

        st.session_state[selection_key] = 0

    selected_index = st.session_state[selection_key]

    if selected_index >= len(sources):

        selected_index = 0

        st.session_state[selection_key] = 0

    st.markdown("---")

    st.subheader("Sources & Document References")

    left_column, right_column = st.columns(
        [0.38, 0.62],
        gap="large"
    )

    # ======================================
    # LEFT PANEL - RETRIEVED SOURCES
    # ======================================

    with left_column:

        st.markdown(
            '<div class="source-title">Retrieved Sources</div>',
            unsafe_allow_html=True
        )

        for index, source in enumerate(sources):

            is_selected = index == selected_index

            page_number = source["page"]

            if is_selected:

                label = f"✓  Page {page_number}"

            else:

                label = f"📄  Page {page_number}"

            if st.button(

                label,

                key=f"source_{message_index}_{index}",

                use_container_width=True,

                type="primary" if is_selected else "secondary"

            ):

                st.session_state[selection_key] = index

                st.rerun(scope="fragment")

            st.caption(
                source["file"]
            )

            with st.expander("View retrieved content"):

                st.write(
                    source["content"]
                )

    # ======================================
    # RIGHT PANEL - PDF PAGE PREVIEW
    # ======================================

    with right_column:

        selected_source = sources[
            st.session_state[selection_key]
        ]

        st.markdown(
            '<div class="preview-title">PDF Page Preview</div>',
            unsafe_allow_html=True
        )

        st.caption(
            f"{selected_source['file']} "
            f"| Page {selected_source['page']}"
        )

        render_pdf_page(
            selected_source
        )


# ==========================================
# SIDEBAR - DOCUMENT MANAGEMENT
# ==========================================

with st.sidebar:

    st.header("Document Management")

    uploaded_files = st.file_uploader(

        "Upload PDF Documents",

        type=["pdf"],

        accept_multiple_files=True,

        key="pdf_uploader"

    )

    if st.button(
        "Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:

            st.warning(
                "Please upload at least one PDF."
            )

        else:

            try:

                with st.spinner(
                    "Processing uploaded documents..."
                ):

                    result = pipeline.ingest_documents(
                        uploaded_files
                    )

                st.session_state.processed_status = result

                if result["chunks"] > 0:

                    st.success(
                        "Documents processed successfully!"
                    )

                elif result["skipped"] > 0:

                    st.info(
                        "These documents have already been processed."
                    )

                else:

                    st.warning(
                        "No new documents were processed."
                    )

            except Exception as e:

                st.error(
                    f"Processing Error: {str(e)}"
                )

    # ======================================
    # PROCESSING INFORMATION
    # ======================================

    if st.session_state.processed_status:

        result = st.session_state.processed_status

        st.divider()

        st.caption(
            f"Pages loaded: {result['documents']}"
        )

        st.caption(
            f"Chunks created: {result['chunks']}"
        )

        st.caption(
            f"Duplicates skipped: {result['skipped']}"
        )

        for error in result["errors"]:

            st.warning(error)

    # ======================================
    # RETRIEVAL SETTINGS
    # ======================================

    st.divider()

    st.header("Retrieval Settings")

    top_k = st.slider(

        "Number of retrieved chunks",

        min_value=1,

        max_value=10,

        value=4

    )

    pipeline.top_k = top_k

    # ======================================
    # KNOWLEDGE BASE MANAGEMENT
    # ======================================

    st.divider()

    if st.button(
        "Clear Knowledge Base",
        use_container_width=True
    ):

        pipeline.clear_vectorstore()

        st.session_state.messages = []

        st.session_state.processed_status = None

        for key in list(st.session_state.keys()):

            if key.startswith("selected_source_"):

                del st.session_state[key]

        st.success(
            "Knowledge base cleared successfully."
        )

        st.rerun()

    # ======================================
    # CHAT HISTORY MANAGEMENT
    # ======================================

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []

        for key in list(st.session_state.keys()):

            if key.startswith("selected_source_"):

                del st.session_state[key]

        st.rerun()


# ==========================================
# CHAT HISTORY DISPLAY
# ==========================================

for message_index, message in enumerate(
    st.session_state.messages
):

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

        if message["role"] == "assistant":

            if message.get("sources"):

                render_source_viewer(

                    message["sources"],

                    message_index

                )

            if message.get("rewritten_query"):

                with st.expander(
                    "Retrieval Debug Information"
                ):

                    st.write("Original Query:")

                    st.code(
                        message.get("original_query", "")
                    )

                    st.write("Rewritten Query:")

                    st.code(
                        message["rewritten_query"]
                    )

                    st.write("Retrieved Chunks:")

                    for index, source in enumerate(

                        message["sources"],

                        1

                    ):

                        st.write(
                            f"Chunk {index}"
                        )

                        st.write(
                            source["content"]
                        )

                        st.divider()


# ==========================================
# USER QUESTION INPUT
# ==========================================

question = st.chat_input(
    "Ask a question about your uploaded documents..."
)


if question:

    previous_history = (
        st.session_state.messages.copy()
    )

    st.session_state.messages.append({

        "role": "user",

        "content": question

    })

    try:

        with st.spinner(
            "Understanding query, retrieving documents "
            "and generating answer..."
        ):

            result = pipeline.ask_question(

                question,

                previous_history

            )

        st.session_state.messages.append({

            "role": "assistant",

            "content": result["answer"],

            "sources": result["sources"],

            "rewritten_query": result["rewritten_query"],

            "original_query": question

        })

        st.rerun()

    except Exception as e:

        st.session_state.messages.append({

            "role": "assistant",

            "content": f"Error: {str(e)}"

        })

        st.rerun()
