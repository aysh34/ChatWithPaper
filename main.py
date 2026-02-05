import os
from pathlib import Path
from typing import List, Optional
import langchain
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Constants
SUPPORTED_EXTENSIONS = {".txt", ".pdf"}
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_RETRIEVAL_K = 4


def load_documents(file_path):
    """Load documents based on file extension."""
    try:
        # Validate file existence
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Get file extension
        ext = os.path.splitext(file_path)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {ext}. "
                f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
            )

        # Load documents based on extension
        if ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".pdf":
            loader = PyPDFLoader(file_path)

        documents = loader.load()
        return documents

    except FileNotFoundError:
        raise
    except ValueError:
        raise
    except Exception as e:
        raise Exception(f"Failed to load document: {str(e)}")


def split_documents(
    documents,
    chunk_size=DEFAULT_CHUNK_SIZE,
    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
):
    """Split documents into smaller chunks."""
    try:
        if not documents:
            raise ValueError("No documents provided for splitting")

        if chunk_size <= 0 or chunk_overlap < 0:
            raise ValueError(
                "chunk_size must be positive and chunk_overlap non-negative"
            )

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        split_docs = text_splitter.split_documents(documents)
        return split_docs

    except ValueError:
        raise
    except Exception as e:
        raise Exception(f"Failed to split documents: {str(e)}")


def create_vector_store(documents, model_name=DEFAULT_EMBEDDING_MODEL):
    """Create a FAISS vector store from documents."""
    try:
        if not documents:
            raise ValueError("No documents provided for vector store creation")

        embeddings = SentenceTransformerEmbeddings(model_name=model_name)
        vector_store = FAISS.from_documents(documents, embeddings)
        return vector_store

    except ValueError:
        raise
    except Exception as e:
        raise Exception(f"Failed to create vector store: {str(e)}")


def format_docs(docs):
    # Return a single string
    return "\n\n".join(
        [f"[Source {i+1}]\n{doc.page_content}" for i, doc in enumerate(docs)]
    )


def create_prompt_template():
    """Create a prompt template for research-focused question answering."""
    template = (
        "You are an AI research assistant specialized in analyzing academic and technical documents. "
        "Your goal is to provide accurate, well-cited answers based solely on the provided context.\n\n"
        "CONTEXT:\n"
        "{context}\n\n"
        "INSTRUCTIONS:\n"
        "- Answer the question using only information from the context above\n"
        "- Be precise and comprehensive in your response\n"
        "- Cite specific information when making claims\n"
        "- If the context contains partial information, state what you know and what's missing\n"
        "- If the context doesn't contain relevant information, clearly state: 'I don't have enough information in the provided context to answer this question.'\n"
        "- For research purposes, provide detailed explanations when appropriate\n"
        "- Use academic tone and terminology when relevant\n\n"
        "QUESTION: {question}\n\n"
        "ANSWER:"
    )
    return PromptTemplate(input_variables=["context", "question"], template=template)


def generate_answer(
    vector_store,
    question,
    model="gemini-2.5-flash",
    temperature=0.2,
    k=DEFAULT_RETRIEVAL_K,
):
    """Generate an answer to a question using RAG with LCEL chaining."""
    try:
        # Validate API key
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY not found in environment. "
                "Please add it to your .env file."
            )

        # Step 1: Create retriever from vector store
        retriever = vector_store.as_retriever(search_kwargs={"k": k})

        # Step 2: Build parallel chain (retriever + question)
        parallel_chain = RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )

        # Step 3: Get prompt template
        prompt_template = create_prompt_template()

        # Step 4: Initialize LLM
        llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=temperature,
        )

        # Step 5: Create parser
        parser = StrOutputParser()

        # Step 6: Chain everything together with pipe operator
        main_chain = parallel_chain | prompt_template | llm | parser

        # Step 7: Invoke the chain
        answer = main_chain.invoke(question)
        return answer

    except ValueError:
        raise
    except Exception as e:
        raise Exception(f"Failed to generate answer: {str(e)}")
