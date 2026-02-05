# ChatWithPaper

Stop switching between your PDF reader and search engines. ChatWithPaper lets you have actual conversations with your research papers, technical docs, and reports. Upload a document, ask questions, get answers backed by the content you're reading.

## What It Does

ChatWithPaper is a RAG (Retrieval-Augmented Generation) application built for anyone who works with dense documents. Whether you're a researcher trying to extract key findings, a student working through technical papers, or a professional reviewing reports, this tool helps you understand documents faster.

Here's what it actually does:

- Breaks down your PDFs and text files into searchable chunks
- Finds the most relevant sections when you ask a question
- Generates answers using Google's Gemini AI, grounded in your document's content
- Runs locally with a clean web interface built on Streamlit

No cloud storage. No data collection. Just you and your documents.

## Getting Started

**1. Clone and set up your environment**

```bash
git clone https://github.com/aysh34/ChatWithPaper
cd RAG
python -m venv myenv
myenv\Scripts\activate  # Windows
# source myenv/bin/activate  # Mac/Linux
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Add your API key**

Create a `.env` file in the root directory:

```
GOOGLE_API_KEY=your_actual_api_key_here
```

Get your API key from [Google AI Studio](https://makersuite.google.com/app/apikey).

**4. Run the app**

```bash
streamlit run app.py
```

The app opens in your browser at `localhost:8501`.

## How to Use It

**Upload Tab**: Drop in your PDF or TXT file. The app processes it and creates a searchable vector database.

**Chat Tab**: Ask questions about your document. The AI pulls relevant sections and generates answers based on what's actually in the file.

**Settings Tab**: Tweak how the document gets chunked and how many chunks get retrieved per question. Smaller chunks give more precise answers but might miss context. Larger chunks capture more context but can be less specific.

## What You Can Configure

**Chunk Size** (200-2000 characters): How big each text segment is. Default is 1000.
**Chunk Overlap** (0-500 characters): How much chunks overlap. Default is 200. This helps preserve context across boundaries.
**Retrieval Count** (1-10): How many relevant chunks to pull for each question. Default is 4.

You don't need to mess with these unless you're getting poor results. The defaults work well for most documents.

## Project Structure

```
RAG/
├── app.py              # Streamlit UI
├── main.py             # Core RAG logic
├── style.css           # UI styling
├── requirements.txt    # Python packages
├── .env               # Your API key (create this)
├── .gitignore         # Keeps secrets out of git
└── README.md          # This file
```

## What It Won't Do

Let's be real about limitations:

- It can't understand images, tables, or complex formatting in PDFs
- Answers are only as good as the content in your document
- Very large documents (100+ pages) might be slow to process
- It won't remember previous conversations unless you're in the same session

## Common Issues

**"API key not found"**: Make sure your `.env` file is in the root directory and formatted correctly.

**Slow processing**: Large PDFs take time. The app is processing every page and creating embeddings.

**Generic or wrong answers**: Try adjusting the retrieval count in Settings. Sometimes pulling more context helps.

**App won't start**: Check that all dependencies installed correctly with `pip list`.

## Tech Stack

Built with LangChain for the RAG pipeline, FAISS for vector search, Google Gemini for language generation, and Streamlit for the interface. Uses sentence-transformers for creating embeddings.

## License

MIT - Use it however you want.
