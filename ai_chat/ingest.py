import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

# CONFIGURATION
# We resolve paths relative to this script's location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_PATH = os.path.join(BASE_DIR, "../content")
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

# API KEYS
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def create_vector_db():
    if not os.path.exists(DOCS_PATH):
        print(f"Error: Could not find {DOCS_PATH}. Are you in the ai_chat folder?")
        return

    print("Loading Odoo documentation from 'content' folder...")
    # Load all .rst files
    loader = DirectoryLoader(DOCS_PATH, glob="**/*.rst", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    docs = loader.load()
    print(f"Loaded {len(docs)} documents.")

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    # Create Embeddings (Switching to OpenAI for stability)
    print("Generating embeddings with OpenAI...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)
    
    # Save to Disk
    # Batch processing is still good practice, but OpenAI is much faster/reliable
    import time

    # Initialize DB to check progress
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    existing_count = db._collection.count()
    print(f"Found {existing_count} existing documents in DB.")

    # Skip already processed chunks
    if existing_count > 0:
        print(f"Resuming... Skipping first {existing_count} chunks.")
        chunks = chunks[existing_count:]
    
    total_chunks = len(chunks)
    
    if total_chunks == 0:
        print("All documents have already been processed!")
        return

    batch_size = 100 # OpenAI can handle larger batches easily
    print(f"Processing {total_chunks} remaining chunks in batches of {batch_size}...")

    try:
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            print(f"Processing batch {i // batch_size + 1}/{total_chunks // batch_size + 1}...")
            
            # Add to existing DB
            db.add_documents(batch)
            
            # Tiny sleep just to be safe, but usually not needed for OpenAI embeddings
            time.sleep(0.5)
            
    except Exception as e:
        print(f"\nStopped early due to error: {e}")
        print("Saving progress so far...")

    print(f"Database saved to {DB_PATH}")

if __name__ == "__main__":
    create_vector_db()