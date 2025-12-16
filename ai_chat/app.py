import streamlit as st
import os
import base64
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# CONFIGURATION
# We assume OPENAI_API_KEY is set in environment or hardcoded here (user preference)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not found. Please set it in the .env file.")
    st.stop()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

# Page Config
st.set_page_config(page_title="Odoo Docs Assistant", layout="wide")
st.title("🤖 Odoo Documentation Assistant")

# Helper to encode image
def encode_image(uploaded_file):
    return base64.b64encode(uploaded_file.read()).decode('utf-8')

# Load Resources (Cached)
@st.cache_resource
def load_resources(model_name="gpt-4o-mini"):
    # 1. Load DB
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)
    db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 5})
    
    # 2. Setup OpenAI Chat Model
    llm = ChatOpenAI(model=model_name, temperature=1, openai_api_key=OPENAI_API_KEY)
    
    return retriever, llm

# Sidebar
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/5/55/Odoo_logo.png", width=150)
    st.title("Settings")
    
    # Model Selector
    model_name = st.selectbox(
        "Choose AI Model", 
        ["gpt-5-mini", "gpt-5.1", "gpt-4o-mini", "gpt-4o"],
        index=0,
        help="Mini models are faster & cheaper. Standard models (4o, 5.1) are smarter but more expensive."
    )
    
    st.divider()
    st.header("Upload Image")
    
    # Session state for uploader reset
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
        
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'], key=f"uploader_{st.session_state.uploader_key}")
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        
    st.divider()
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

retriever, llm = load_resources(model_name)

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "image" in message:
            st.image(base64.b64decode(message["image"]), use_container_width=True)
        if "sources" in message:
            with st.status("📚 Sources", state="complete", expanded=False):
                for source in message["sources"]:
                    st.caption(f"📄 {os.path.basename(source)}")
    
    # Render suggestions only for the LAST message if it's from assistant
    if i == len(st.session_state.messages) - 1 and message["role"] == "assistant" and "suggestions" in message:
        cols = st.columns(len(message["suggestions"]))
        for j, suggestion in enumerate(message["suggestions"]):
            if cols[j].button(suggestion, key=f"sugg_{i}_{j}"):
                st.session_state.messages.append({"role": "user", "content": suggestion})
                st.rerun()

# User Input (Typed)
if prompt := st.chat_input("Ask about Odoo modules, setup, or features..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

# Reactive Generation Logic
# Checks if the last message is from the user and needs a response
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    prompt = st.session_state.messages[-1]["content"]
    
    # Check for Image Upload processing
    image_data = None
    if uploaded_file:
        uploaded_file.seek(0)
        image_data = encode_image(uploaded_file)
        # Update the User message in state to include the image for display
        st.session_state.messages[-1]["image"] = image_data
        
        # Also force a visual refresh of the last user message just in case
        # (Though usually the top loop covers it, this ensures image shows up if it wasn't there before)

    # 1. Retrieve Context (Text Only)
    docs = retriever.invoke(prompt)
    context_text = "\n\n".join([d.page_content for d in docs])
    
    sources = list(set([d.metadata.get('source', 'Unknown') for d in docs]))

    # 2. Prepare Messages for LLM
    system_prompt = f"""You are an expert Odoo Functional Consultant.
Answer the question based ONLY on the following context and the provided image (if any).
If the image shows an error or Odoo interface, explain it using the context.

<context>
{context_text}
</context>
"""
    messages = [SystemMessage(content=system_prompt)]
    
    # Add Conversation History (Text Only) - Exclude the very last one (which is current)
    # Be careful: we want history BEFORE the current query.
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))

    # Current User Message (Text + Optional Image)
    user_content = [{"type": "text", "text": prompt}]
    if image_data:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}
        })
    messages.append(HumanMessage(content=user_content))

    # 4. Generate Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Stream response
        for chunk in llm.stream(messages):
            if chunk.content:
                full_response += chunk.content
                message_placeholder.markdown(full_response + "▌")
        
        message_placeholder.markdown(full_response)
            
        # Display Sources
        if sources:
            with st.status("📚 Sources", state="complete", expanded=False):
                for source in sources:
                    st.caption(f"📄 {os.path.basename(source)}")
    
    # 5. Generate Suggestions
    suggestions = []
    with st.spinner("Generating suggestions..."):
        try:
            suggestion_prompt = [
                SystemMessage(content="You are a helpful assistant. Generate 3 short, relevant follow-up questions based on the previous answer. Output ONLY the questions, one per line."),
                HumanMessage(content=f"Previous Answer: {full_response}")
            ]
            temp_suggestions = llm.invoke(suggestion_prompt).content.split("\n")
            suggestions = [s.strip() for s in temp_suggestions if s.strip()]
        except Exception:
            pass 
            
    # Save Assistant Response
    st.session_state.messages.append({
        "role": "assistant", 
        "content": full_response,
        "sources": sources,
        "suggestions": suggestions
    })
    
    # Rerun to show suggestions buttons
    st.rerun()