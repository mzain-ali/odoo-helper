# Odoo Documentation AI Assistant

This project is an AI-powered interactive chatbot designed to help users navigate and understand Odoo documentation. It uses **Retrieval-Augmented Generation (RAG)** to provide accurate, context-aware answers based on the official Odoo documentation files (`.rst` format).

## 🚀 How It Works

1.  **Ingestion**: The system reads `.rst` files from the `../content` directory.
2.  **Processing**: It splits the text into manageable chunks.
3.  **Embedding**: These chunks are converted into vector embeddings using OpenAI's `text-embedding-3-small` model.
4.  **Storage**: Embeddings are stored in a local **ChromaDB** vector database.
5.  **Retrieval**: When you ask a question, the system finds the most relevant documentation chunks.
6.  **Generation**: It uses **GPT-4o** (or mini) to generate a helpful answer based on the retrieved context.

## 🛠️ Setup & Installation

### 1. Prerequisites
- Python 3.9+
- An OpenAI API Key

### 2. Installation
Navigate to the `ai_chat` directory and install the required dependencies:

```bash
pip install -r requirement.txt
```

### 3. Environment Configuration
Create a `.env` file in the `ai_chat` directory (if it doesn't exist) and add your OpenAI API key:

```env
OPENAI_API_KEY=sk-proj-your-actual-api-key-here
```
> **Note**: A template or existing `.env` file may already be set up for you.

## 📚 Data Ingestion

Before using the chat, you need to build the database from the documentation files.

Run the ingestion script:

```bash
python ingest.py
```
This script will:
- Load `.rst` files from `../content`.
- Create/Update the vector database in `chroma_db/`.

_You only need to run this when the documentation source files change._

## 🖥️ Running the Application

To start the chat interface:

```bash
streamlit run app.py
```
This will open the application in your default web browser (usually at `http://localhost:8501`).

## 📂 Project Structure

- **`app.py`**: The main Streamlit web application.
- **`ingest.py`**: Script to process documentation and populate the database.
- **`check_db.py`**: Utility script to check the number of documents in the database.
- **`chroma_db/`**: Directory where the vector database is stored.
- **`.env`**: Configuration file for API keys (keep secret!).
- **`requirement.txt`**: List of Python dependencies.

## 🧠 Key Technologies
- **Streamlit**: User Interface.
- **LangChain**: Framework for LLM applications.
- **ChromaDB**: Vector Database for semantic search.
- **OpenAI**: Embeddings and Chat Models.
