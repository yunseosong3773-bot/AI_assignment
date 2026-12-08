# University Policy AI Agent

A local Retrieval-Augmented Generation (RAG) question-answering application for university policy documents built with **Python**, **Streamlit**, **ChromaDB**, and **Ollama**. Users can upload a policy PDF (such as `luc-shb.pdf`), index its pages into a persistent ChromaDB vector database, ask natural-language questions, view cited PDF page numbers and retrieved chunks, and run automated evaluation experiments.

## Project Structure

- `app.py`: Streamlit web interface for uploading policy PDFs, building/rebuilding the ChromaDB index, adjusting retrieval/model settings, and chatting with the policy assistant.
- `policy_rag.py`: Core RAG pipeline module covering PDF page extraction, word- or character-based chunking with overlap, Ollama embeddings (`embeddinggemma`), persistent ChromaDB storage/retrieval, prompt construction, and Ollama LLM generation (`gemma3:4b`).
- `run_experiments.py`: Automated evaluation script for running Experiment 1 (`exp1_accuracy.csv`), Experiment 2 (`exp2_chunk_size.csv`), and Experiment 3 (`exp3_top_k.csv`).
- `luc-shb.pdf`: Sample Leiden University College policy handbook used for testing.

## 1. Install Dependencies

Create and activate a virtual environment (recommended), then install the required Python packages:

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note:** If you do not yet have a `requirements.txt` file, make sure your environment installs `streamlit`, `ollama`, `langchain-chroma`, `langchain-core`, `langchain-ollama`, `langchain-text-splitters`, `pypdf`, and `pandas`.

## 2. Install and Run Ollama

1. Download and install **Ollama** from [https://ollama.com](https://ollama.com).
2. Start the Ollama service or local server if it is not already running:

```bash
ollama serve
```

3. Verify that Ollama is reachable:

```bash
ollama list
```

## 3. Pull Required Ollama Models

The default configuration in `policy_rag.py` uses `embeddinggemma` for embeddings and `gemma3:4b` for answer generation:

```bash
ollama pull embeddinggemma
ollama pull gemma3:4b
```

*(Optional)* You can also switch to another locally installed Ollama model (such as `qwen3:14b`) in the Streamlit sidebar or in `policy_rag.py`.

## 4. Start the Streamlit Application

Run the Streamlit app from the project root directory:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`) in your browser.

## 5. Upload and Index a PDF

1. In the **1. Upload Policy PDF & Build Vector Database** section of the web app, click **Browse files** and select a policy PDF (e.g., `luc-shb.pdf`).
2. *(Optional)* Adjust **Chunk length unit** (`words` or `chars`), **Chunk size** (default: `180`), **Chunk overlap** (default: `35`), **Retrieval depth (`top_k`)** (default: `3`), model names, or **ChromaDB Directory** (default: `./chroma_policy_db_v2`) in the left sidebar.
3. Click **Process PDF & Build / Rebuild ChromaDB** and wait for indexing to complete. The app will display extracted pages, stored chunks, and build time.

> **Tip (Windows File Locking):** Rebuilding with `rebuild=True` recreates the target ChromaDB directory (`shutil.rmtree`). If you run into Windows file-locking issues (`[WinError 32]`), specify a distinct ChromaDB directory path (such as `./chroma_policy_db_v2`) or close competing processes holding the folder.

## 6. Ask Questions

1. Go to **2. Ask Policy Questions** and type a natural-language question in the chat input box at the bottom.
2. Review the generated answer, which is restricted to the retrieved policy passages, cites supporting **PDF Page References**, and states when an answer is not found in the document.
3. Toggle **Display retrieved text chunks** in the sidebar to inspect the exact chunks, page numbers, and chunk IDs retrieved for each response, or click **Clear Conversation** to reset the chat history.

## 7. Running Evaluation Experiments (Optional)

To reproduce the benchmark CSV outputs (`exp1_accuracy.csv`, `exp2_chunk_size.csv`, and `exp3_top_k.csv`) with `luc-shb.pdf` in the working directory:

```bash
python run_experiments.py
```
