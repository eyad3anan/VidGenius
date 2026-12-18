"""
VidGenius: YouTube RAG Agent
----------------------------
Main Streamlit interface for transcript analysis, note generation,
and conversational RAG-based chat from YouTube videos.
"""

import streamlit as st
import logging

from youtube_video_summarizer.rag_pipeline import VidGeniusAgent

logger = logging.getLogger("VidGeniusApp")


def run_step(error_label, fn, *args):
    """Run an agent call; on failure show the error in the UI and stop this run."""
    try:
        return fn(*args)
    except Exception as e:
        logger.exception(error_label)
        st.error(f"⚠️ {error_label}: {e}")
        st.stop()

# -------------------------------------------------------------------
# Page Config
# -------------------------------------------------------------------
st.set_page_config(
    page_title="VidGenius | YouTube RAG Agent",
    page_icon="🎬",
    layout="wide",
)

# Display name -> language name passed to the model
RESPONSE_LANGUAGES = {
    "العربية (Arabic)": "Arabic",
    "English": "English",
}

# -------------------------------------------------------------------
# Sidebar – User Inputs
# -------------------------------------------------------------------
with st.sidebar:
    st.title("🎬 VidGenius")
    st.markdown("#### Transform YouTube videos into knowledge.")
    st.markdown("---")

    youtube_url = st.text_input(
        "🔗 YouTube URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    response_language_label = st.selectbox(
        "💬 Answer Language",
        list(RESPONSE_LANGUAGES.keys()),
        index=0,
    )
    response_language = RESPONSE_LANGUAGES[response_language_label]

    task_option = st.radio(
        "🧠 What would you like to do?",
        ["Chat with Video", "Generate Notes"],
    )

    start_button = st.button("✨ Start Processing")

    st.markdown("---")
    st.caption("Built with ❤️ using Gemini & LangChain")

# Right-to-left layout for Arabic output (chat messages, notes, topics)
if response_language == "Arabic":
    st.markdown(
        """
        <style>
        [data-testid="stMain"] [data-testid="stMarkdownContainer"],
        [data-testid="stChatInput"] textarea {
            direction: rtl;
            text-align: right;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# -------------------------------------------------------------------
# Main Page – Header
# -------------------------------------------------------------------
st.title("🎥 VidGenius: AI-Powered YouTube Understanding")
st.markdown(
    """
    Paste a YouTube video link, and VidGenius will extract its transcript,
    summarize it into structured notes, or let you **chat with the video** itself using RAG.
    """
)
st.divider()

# -------------------------------------------------------------------
# Session Initialization
# -------------------------------------------------------------------
if "agent" not in st.session_state:
    st.session_state.agent = None
if "vectorstore_ready" not in st.session_state:
    st.session_state.vectorstore_ready = False
if "messages" not in st.session_state:
    st.session_state.messages = []

# Keep the agent in sync if the user changes the answer language mid-chat
if st.session_state.agent is not None:
    st.session_state.agent.response_language = response_language

# -------------------------------------------------------------------
# Processing Flow
# -------------------------------------------------------------------
if start_button:
    if not youtube_url:
        st.error("⚠️ Please enter a valid YouTube URL.")
        st.stop()

    # New video -> fresh agent and fresh chat
    st.session_state.agent = run_step(
        "Could not start the agent", VidGeniusAgent, None, response_language
    )
    st.session_state.vectorstore_ready = False
    st.session_state.messages = []
    agent = st.session_state.agent

    with st.spinner("Step 1/2 🕓 Fetching transcript..."):
        transcript = run_step("Failed to fetch transcript", agent.get_transcript, youtube_url)

    # The transcript is kept in its original language (no translation to
    # English). Gemini and its embeddings are multilingual, and the prompts
    # tell the model which language to answer in.
    st.session_state.transcript = transcript

    # ---------------------- NOTES MODE ----------------------
    if task_option == "Generate Notes":
        with st.spinner("Step 2/2 🧩 Extracting key topics..."):
            topics = run_step("Topic extraction failed", agent.get_important_topics, transcript)
        st.subheader("📘 Key Topics")
        st.markdown(topics)
        st.markdown("---")

        with st.spinner("📝 Generating concise notes..."):
            notes = run_step("Note generation failed", agent.generate_notes, transcript)
        st.subheader("🧾 Notes Summary")
        st.markdown(notes)

        st.success("✅ Notes generated successfully!")
        st.download_button(
            label="💾 Download Notes (Markdown)",
            data=notes,
            file_name="vidgenius_notes.md",
        )

    # ---------------------- CHAT MODE ----------------------
    elif task_option == "Chat with Video":
        with st.spinner("Step 2/2 🧠 Creating vector store for RAG..."):
            run_step("Vector store creation failed", agent.create_vector_store, transcript)
        st.session_state.vectorstore_ready = True
        st.success("✅ Vector store ready! Start chatting below 👇")

# -------------------------------------------------------------------
# Chat Interface
# -------------------------------------------------------------------
if (
    task_option == "Chat with Video"
    and st.session_state.get("vectorstore_ready")
    and st.session_state.get("agent")
):
    st.divider()
    st.subheader("💬 Chat with the Video")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    user_query = st.chat_input("Ask something about the video...")
    if user_query:
        # Display user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = run_step("RAG query failed", st.session_state.agent.rag_answer, user_query)
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
