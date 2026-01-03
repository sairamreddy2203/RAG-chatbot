"""RAG Chatbot - Premium UI Design."""

import streamlit as st
import time
from pathlib import Path

import config
from src.rag_engine import RAGEngine
from src.chat_history import ChatHistory

# Page config
st.set_page_config(
    page_title="RAG Chat Bot",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium CSS
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Root variables - Light Theme */
    :root {
        --bg-primary: #ffffff;
        --bg-secondary: #f8fafc;
        --bg-tertiary: #f1f5f9;
        --bg-hover: #e2e8f0;
        --accent: #6366f1;
        --accent-light: #818cf8;
        --accent-glow: rgba(99, 102, 241, 0.12);
        --success: #10b981;
        --warning: #f59e0b;
        --text-primary: #1e293b;
        --text-secondary: #475569;
        --text-muted: #94a3b8;
        --border: #e2e8f0;
        --user-bg: #eef2ff;
        --assistant-bg: #f8fafc;
        --shadow: rgba(0, 0, 0, 0.08);
    }

    /* Global styles */
    .stApp {
        background: linear-gradient(180deg, var(--bg-primary) 0%, var(--bg-secondary) 100%);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Hide Streamlit elements */
    #MainMenu, footer, header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* Main container */
    .main .block-container {
        max-width: 1200px;
        padding: 1rem 2rem 6rem 2rem;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: var(--bg-secondary);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }

    /* All text in sidebar */
    [data-testid="stSidebar"] * {
        color: var(--text-primary) !important;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }

    ::-webkit-scrollbar-track {
        background: var(--bg-secondary);
    }

    ::-webkit-scrollbar-thumb {
        background: #cbd5e1;
        border-radius: 3px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #94a3b8;
    }

    /* Header styles */
    .app-header {
        background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-tertiary) 100%);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        gap: 16px;
    }

    .app-logo {
        width: 48px;
        height: 48px;
        background: linear-gradient(135deg, var(--accent) 0%, #8b5cf6 100%);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        box-shadow: 0 4px 20px var(--accent-glow);
    }

    .app-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
    }

    .app-subtitle {
        font-size: 0.875rem;
        color: var(--text-secondary);
        margin: 0;
    }

    /* Chat container */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 16px;
    }

    /* Message styles */
    .message-wrapper {
        display: flex;
        gap: 12px;
        padding: 20px 24px;
        border-radius: 16px;
        animation: fadeIn 0.3s ease;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .user-message {
        background: linear-gradient(135deg, var(--user-bg) 0%, #e0e7ff 100%);
        border: 1px solid rgba(99, 102, 241, 0.2);
        margin-left: 48px;
        box-shadow: 0 2px 8px var(--shadow);
    }

    .assistant-message {
        background: var(--bg-primary);
        border: 1px solid var(--border);
        box-shadow: 0 2px 8px var(--shadow);
    }

    .message-avatar {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        flex-shrink: 0;
    }

    .user-avatar {
        background: linear-gradient(135deg, var(--accent) 0%, #8b5cf6 100%);
    }

    .bot-avatar {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
    }

    .message-content {
        flex: 1;
        color: var(--text-primary);
        line-height: 1.7;
        font-size: 0.95rem;
    }

    .message-content p {
        margin: 0 0 12px 0;
    }

    .message-content p:last-child {
        margin-bottom: 0;
    }

    /* Source citation cards */
    .sources-container {
        margin-top: 16px;
        padding-top: 16px;
        border-top: 1px solid var(--border);
    }

    .sources-title {
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 12px;
    }

    .source-card {
        background: var(--bg-tertiary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 8px;
        transition: all 0.2s ease;
        box-shadow: 0 1px 3px var(--shadow);
    }

    .source-card:hover {
        border-color: var(--accent);
        transform: translateX(4px);
        box-shadow: 0 4px 12px var(--shadow);
    }

    .source-header {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 8px;
    }

    .source-icon {
        width: 24px;
        height: 24px;
        background: var(--accent-glow);
        border-radius: 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
    }

    .source-name {
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--text-primary);
    }

    .source-score {
        margin-left: auto;
        font-size: 0.7rem;
        padding: 2px 8px;
        background: var(--success);
        border-radius: 10px;
        color: white;
        font-weight: 600;
    }

    .source-preview {
        font-size: 0.8rem;
        color: var(--text-secondary);
        line-height: 1.5;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }

    /* Welcome screen */
    .welcome-container {
        text-align: center;
        padding: 80px 40px;
    }

    .welcome-icon {
        width: 80px;
        height: 80px;
        margin: 0 auto 24px;
        background: linear-gradient(135deg, var(--accent) 0%, #8b5cf6 100%);
        border-radius: 24px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        font-weight: 700;
        color: white;
        box-shadow: 0 8px 32px var(--accent-glow);
    }

    .welcome-title {
        font-size: 2.5rem;
        font-weight: 700;
        color: var(--text-primary);
        margin-bottom: 12px;
    }

    .welcome-subtitle {
        font-size: 1.1rem;
        color: var(--text-secondary);
        margin-bottom: 48px;
        max-width: 500px;
        margin-left: auto;
        margin-right: auto;
    }

    /* Feature cards */
    .features-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 16px;
        max-width: 800px;
        margin: 0 auto;
    }

    .feature-card {
        background: var(--bg-primary);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px var(--shadow);
    }

    .feature-card:hover {
        border-color: var(--accent);
        transform: translateY(-4px);
        box-shadow: 0 8px 24px rgba(99, 102, 241, 0.15);
    }

    .feature-icon {
        width: 48px;
        height: 48px;
        margin: 0 auto 16px;
        background: var(--accent-glow);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
        font-weight: 700;
        color: var(--accent);
    }

    .feature-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text-primary);
        margin-bottom: 8px;
    }

    .feature-desc {
        font-size: 0.8rem;
        color: var(--text-secondary);
        line-height: 1.5;
    }

    /* Sidebar components */
    .sidebar-section {
        background: var(--bg-tertiary);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
    }

    .sidebar-title {
        font-size: 0.7rem;
        font-weight: 700;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 12px;
    }

    /* Upload zone */
    .upload-zone {
        border: 2px dashed var(--border);
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        transition: all 0.2s ease;
        background: var(--bg-secondary);
    }

    .upload-zone:hover {
        border-color: var(--accent);
        background: var(--accent-glow);
    }

    /* Document item */
    .doc-item {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 12px;
        background: var(--bg-primary);
        border: 1px solid var(--border);
        border-radius: 8px;
        margin-bottom: 8px;
        transition: all 0.2s ease;
        box-shadow: 0 1px 3px var(--shadow);
    }

    .doc-item:hover {
        border-color: var(--accent);
        box-shadow: 0 2px 8px var(--shadow);
    }

    .doc-icon {
        width: 32px;
        height: 32px;
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 14px;
    }

    .doc-name {
        flex: 1;
        font-size: 0.85rem;
        color: var(--text-primary);
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Status badge */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        background: var(--bg-primary);
        border: 1px solid var(--border);
        border-radius: 20px;
        font-size: 0.75rem;
        color: var(--text-secondary);
        box-shadow: 0 1px 3px var(--shadow);
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--success);
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }

    /* Button overrides */
    .stButton > button {
        background: linear-gradient(135deg, var(--accent) 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
        font-size: 0.85rem;
        transition: all 0.2s ease;
        box-shadow: 0 4px 12px var(--accent-glow);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px var(--accent-glow);
    }

    /* Secondary button */
    .secondary-btn > button {
        background: var(--bg-tertiary) !important;
        border: 1px solid var(--border) !important;
        box-shadow: none !important;
    }

    .secondary-btn > button:hover {
        background: var(--bg-hover) !important;
        border-color: var(--accent) !important;
    }

    /* Input styling */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background: var(--bg-tertiary);
        border: 1px solid var(--border);
        border-radius: 10px;
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }

    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 2px var(--accent-glow);
    }

    /* Chat input */
    .stChatInput {
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 4px;
    }

    .stChatInput > div {
        background: transparent;
    }

    .stChatInput textarea {
        background: transparent !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-secondary);
        border: 1px solid var(--border);
        border-radius: 10px;
        color: var(--text-primary) !important;
        font-size: 0.85rem;
        font-weight: 500;
    }

    .streamlit-expanderHeader:hover {
        border-color: var(--accent);
    }

    .streamlit-expanderContent {
        background: var(--bg-tertiary);
        border: 1px solid var(--border);
        border-top: none;
        border-radius: 0 0 10px 10px;
    }

    /* Slider */
    .stSlider > div > div > div {
        background: var(--accent) !important;
    }

    /* Checkbox */
    .stCheckbox label {
        color: var(--text-primary) !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: var(--bg-tertiary);
        border: 1px dashed var(--border);
        border-radius: 12px;
        padding: 16px;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: var(--accent);
    }

    /* Chat message overrides */
    [data-testid="stChatMessage"] {
        background: transparent;
        border-radius: 16px;
        padding: 0;
    }

    .stChatMessage [data-testid="stMarkdownContainer"] p {
        color: var(--text-primary);
    }

    /* Spinner */
    .stSpinner > div {
        border-color: var(--accent) transparent transparent transparent;
    }

    /* Success/Error messages */
    .stSuccess {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #10b981 !important;
    }

    .stError {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.3);
        color: #ef4444 !important;
    }

    /* Divider */
    hr {
        border: none;
        border-top: 1px solid var(--border);
        margin: 16px 0;
    }

    /* Caption */
    .stCaption {
        color: var(--text-muted) !important;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state."""
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = ChatHistory()

    if "rag_engine" not in st.session_state:
        try:
            st.session_state.rag_engine = RAGEngine(in_memory=False)
            st.session_state.rag_initialized = True
            st.session_state.storage_mode = "docker"
        except Exception:
            try:
                st.session_state.rag_engine = RAGEngine(in_memory=True)
                st.session_state.rag_initialized = True
                st.session_state.storage_mode = "memory"
            except Exception as e:
                st.session_state.rag_initialized = False
                st.session_state.init_error = str(e)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "top_k" not in st.session_state:
        st.session_state.top_k = config.TOP_K

    if "use_hybrid" not in st.session_state:
        st.session_state.use_hybrid = True


def render_sidebar():
    """Render premium sidebar."""
    with st.sidebar:
        # Logo and title
        st.markdown("""
        <div style="display: flex; align-items: center; gap: 12px; padding: 8px 0 24px 0;">
            <div style="width: 40px; height: 40px; background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 700; color: white; box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);">RAG</div>
            <div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #1e293b;">RAG Chat Bot</div>
                <div style="font-size: 0.7rem; color: #64748b;">Intelligent Document Assistant</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Upload section
        st.markdown('<div class="sidebar-title">UPLOAD DOCUMENTS</div>', unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Drop files here",
            type=["pdf", "txt", "md", "docx"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="file_uploader"
        )

        if uploaded_files:
            if st.button("Process Documents", use_container_width=True):
                progress_bar = st.progress(0)
                status_text = st.empty()

                total_chunks = 0
                for i, file in enumerate(uploaded_files):
                    status_text.text(f"Processing {file.name}...")
                    progress_bar.progress((i + 1) / len(uploaded_files))
                    try:
                        chunks = st.session_state.rag_engine.ingest_document(
                            file_content=file.read(),
                            filename=file.name,
                            show_progress=False
                        )
                        total_chunks += chunks
                    except Exception as e:
                        st.error(f"Failed: {file.name}")

                progress_bar.empty()
                status_text.empty()
                if total_chunks > 0:
                    st.success(f"✓ {total_chunks} chunks indexed")
                    time.sleep(1)
                    st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)

        # Knowledge base section
        st.markdown('<div class="sidebar-title">KNOWLEDGE BASE</div>', unsafe_allow_html=True)

        if st.session_state.get("rag_initialized"):
            try:
                stats = st.session_state.rag_engine.get_stats()
                indexed_files = stats.get("indexed_files", [])

                if indexed_files:
                    for filename in indexed_files:
                        col1, col2 = st.columns([5, 1])
                        with col1:
                            ext = Path(filename).suffix.lower()
                            icon = "PDF" if ext == ".pdf" else "DOC"
                            st.markdown(f"""
                            <div class="doc-item">
                                <div class="doc-icon">{icon}</div>
                                <div class="doc-name">{filename}</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with col2:
                            if st.button("×", key=f"del_{filename}", help="Remove"):
                                st.session_state.rag_engine.delete_document(filename)
                                st.rerun()

                    st.caption(f"{stats['vector_store']['points_count']} chunks indexed")
                else:
                    st.markdown("""
                    <div style="text-align: center; padding: 20px; color: #94a3b8; background: #f8fafc; border-radius: 12px; border: 1px dashed #e2e8f0;">
                        <div style="font-size: 0.85rem; color: #64748b;">No documents yet</div>
                        <div style="font-size: 0.75rem;">Upload files to get started</div>
                    </div>
                    """, unsafe_allow_html=True)
            except:
                st.caption("No documents yet")

        st.markdown("<br>", unsafe_allow_html=True)

        # Settings section
        st.markdown('<div class="sidebar-title">SETTINGS</div>', unsafe_allow_html=True)

        st.session_state.top_k = st.slider(
            "Context chunks",
            min_value=1,
            max_value=10,
            value=st.session_state.top_k,
            help="Number of document chunks to retrieve"
        )

        st.session_state.use_hybrid = st.checkbox(
            "Hybrid Search",
            value=st.session_state.use_hybrid,
            help="Combine keyword + semantic search"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Actions
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="secondary-btn">', unsafe_allow_html=True)
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.chat_history.clear()
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # Status footer
        st.markdown("<br>", unsafe_allow_html=True)
        mode_text = "Docker" if st.session_state.get("storage_mode") == "docker" else "Memory"
        st.markdown(f"""
        <div class="status-badge">
            <div class="status-dot"></div>
            {mode_text} Mode
        </div>
        """, unsafe_allow_html=True)


def render_welcome():
    """Render welcome screen."""
    st.markdown("""
    <div class="welcome-container">
        <div class="welcome-icon">RAG</div>
        <div class="welcome-title">Welcome to RAG Chat Bot</div>
        <div class="welcome-subtitle">
            Upload your documents and ask questions. I'll find relevant information and provide accurate, sourced answers.
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">DOC</div>
            <div class="feature-title">Multi-Format Support</div>
            <div class="feature-desc">Upload PDF, TXT, Markdown, and Word documents</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">AI</div>
            <div class="feature-title">Hybrid Search</div>
            <div class="feature-desc">Combines semantic and keyword search for best results</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">SRC</div>
            <div class="feature-title">Source Citations</div>
            <div class="feature-desc">Every answer includes references to source documents</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    # Quick start hint
    st.markdown("""
    <div style="text-align: center; color: #64748b; font-size: 0.85rem;">
        Start by uploading documents in the sidebar
    </div>
    """, unsafe_allow_html=True)


def render_message(role: str, content: str, sources: list = None):
    """Render a single message with custom styling."""
    is_user = role == "user"

    avatar = "U" if is_user else "AI"
    msg_class = "user-message" if is_user else "assistant-message"
    avatar_class = "user-avatar" if is_user else "bot-avatar"

    # Build sources HTML
    sources_html = ""
    if sources and not is_user:
        sources_html = '<div class="sources-container"><div class="sources-title">Sources</div>'
        for i, source in enumerate(sources, 1):
            score = source.get('score', 0)
            score_pct = min(int(score * 100), 100)
            sources_html += f"""
            <div class="source-card">
                <div class="source-header">
                    <div class="source-icon">{i}</div>
                    <div class="source-name">{source['filename']}</div>
                    <div class="source-score">{score_pct}%</div>
                </div>
                <div class="source-preview">{source['text_preview'][:150]}...</div>
            </div>
            """
        sources_html += '</div>'

    st.markdown(f"""
    <div class="message-wrapper {msg_class}">
        <div class="message-avatar {avatar_class}">{avatar}</div>
        <div class="message-content">
            {content}
            {sources_html}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_chat():
    """Render main chat interface."""
    if not st.session_state.get("rag_initialized"):
        st.error(f"⚠️ RAG Engine not initialized: {st.session_state.get('init_error', 'Unknown error')}")
        return

    # Show welcome or messages
    if not st.session_state.messages:
        render_welcome()
    else:
        # Render all messages
        for msg in st.session_state.messages:
            render_message(
                role=msg["role"],
                content=msg["content"],
                sources=msg.get("sources")
            )

    # Chat input
    if prompt := st.chat_input("Ask anything about your documents...", key="chat_input"):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        render_message("user", prompt)

        # Generate response
        with st.spinner(""):
            try:
                result = st.session_state.rag_engine.query(
                    query=prompt,
                    chat_history=st.session_state.chat_history,
                    top_k=st.session_state.get("top_k", config.TOP_K),
                    use_hybrid=st.session_state.get("use_hybrid", True)
                )

                response = result["response"]
                sources = result["sources"]

                # Add assistant message
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "sources": sources
                })

                st.rerun()

            except Exception as e:
                st.error(f"Error: {str(e)}")


def main():
    """Main app entry point."""
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
