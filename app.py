import streamlit as st
import os
from st_on_hover_tabs import on_hover_tabs
from main import (
    load_documents,
    split_documents,
    create_vector_store,
    generate_answer,
)

st.set_page_config(
    page_title="ChatWithPaper - AI Research Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load custom CSS
st.markdown("<style>" + open("./style.css").read() + "</style>", unsafe_allow_html=True)

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "last_file" not in st.session_state:
    st.session_state.last_file = None

# Sidebar with on-hover tabs
with st.sidebar:
    tabs = on_hover_tabs(
        tabName=["Upload", "Chat", "Settings"],
        iconName=["upload", "chat", "settings"],
        default_choice=0,
    )

# Tab 1: Upload Document
if tabs == "Upload":
    st.title("� ChatWithPaper")
    st.write("Upload your research paper or document to get started.")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt"],
    )

    if uploaded_file:
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**File:** {uploaded_file.name}")
            st.info(f"**Size:** {uploaded_file.size / 1024:.2f} KB")

        # Create unique file identifier to detect changes
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"

        # Only process if new file
        if st.session_state.last_file != file_key:
            try:
                # Save uploaded file to disk for processing
                temp_file_path = f"temp_{uploaded_file.name}"
                with open(temp_file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Process the file
                with st.spinner("Processing document..."):
                    documents = load_documents(temp_file_path)

                    # Get settings from session state or use defaults
                    chunk_size = st.session_state.get("chunk_size", 1000)
                    chunk_overlap = st.session_state.get("chunk_overlap", 200)

                    split_docs = split_documents(documents, chunk_size, chunk_overlap)
                    st.session_state.vector_store = create_vector_store(split_docs)
                    st.session_state.last_file = file_key

                    # Clean up temp file
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)

                    st.success(
                        "✅ Document processed successfully! Go to Chat tab to ask questions."
                    )
            except Exception as e:
                st.error(f"Error loading document: {e}")
        else:
            st.success(
                "✅ Document already processed. Go to Chat tab to ask questions."
            )
    else:
        st.info("👆 Please upload a PDF or TXT document to begin.")

# Tab 2: Chat/Ask Questions
elif tabs == "Chat":
    st.title("💬 ChatWithPaper")

    if st.session_state.vector_store is None:
        st.warning("⚠️ Please upload a document first in the Upload tab.")
    else:
        st.write("Ask questions about your document and get AI-powered answers.")

        # Get top_k from session state or use default
        top_k = st.session_state.get("top_k", 4)

        question = st.text_input(
            "Enter your question here", placeholder="What are the main findings?"
        )
        ask_button = st.button("🔍 Ask", type="primary")

        if ask_button:
            try:
                if not question.strip():
                    st.warning("Please enter a question.")
                else:
                    with st.spinner("Generating answer..."):
                        answer = generate_answer(
                            st.session_state.vector_store, question, k=top_k
                        )
                        st.subheader("📝 Answer:")
                        st.write(answer)

            except Exception as e:
                st.error(f"Error generating answer: {e}")

# Tab 3: Settings
elif tabs == "Settings":
    st.title("⚙️ ChatWithPaper Settings")
    st.write("Configure the RAG system parameters.")

    st.subheader("Document Processing Settings")
    chunk_size = st.number_input(
        "Chunk Size",
        min_value=200,
        max_value=2000,
        value=st.session_state.get("chunk_size", 1000),
        step=100,
        help="Size of each text chunk in characters",
    )
    chunk_overlap = st.number_input(
        "Chunk Overlap",
        min_value=0,
        max_value=500,
        value=st.session_state.get("chunk_overlap", 200),
        step=10,
        help="Number of overlapping characters between chunks",
    )

    st.subheader("Retrieval Settings")
    top_k = st.number_input(
        "Number of Documents to Retrieve",
        min_value=1,
        max_value=10,
        value=st.session_state.get("top_k", 4),
        help="How many relevant chunks to retrieve for each question",
    )

    if st.button("💾 Save Settings"):
        st.session_state.chunk_size = chunk_size
        st.session_state.chunk_overlap = chunk_overlap
        st.session_state.top_k = top_k
        st.success(
            "✅ Settings saved! Re-upload your document in the Upload tab to apply new chunk settings."
        )

    st.divider()
    st.subheader("About ChatWithPaper")
    st.info(
        "**ChatWithPaper** uses Retrieval-Augmented Generation to help you "
        "analyze and extract information from research papers and documents.\n\n"
        "**How it works:**\n"
        "1. Upload your document\n"
        "2. Document is split into chunks and embedded\n"
        "3. Ask questions and get AI-powered answers based on the document content"
    )
