import os
import re
import time
import logging
from typing import Optional

from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VidGeniusAgent")


def extract_video_id(url: str) -> str:
    """Extracts the YouTube video ID from any valid YouTube URL."""
    match = re.search(r"(?:v=|\/)([0-9A-Za-z_-]{11}).*", url)
    if not match:
        raise ValueError("Invalid YouTube URL.")
    return match.group(1)


class VidGeniusAgent:
    """
    Core agent for handling transcript extraction, topic detection,
    note generation, and RAG-based QA.

    UI-agnostic: methods raise on failure; the caller decides how to show errors.

    `language` is an optional caption language code (e.g. "ar", "en"). When
    left as None, the transcript is picked automatically from what the video has.
    `response_language` is the language the model writes its output in
    (e.g. "Arabic", "English").
    """

    def __init__(
        self,
        language: Optional[str] = None,
        response_language: str = "Arabic",
        model_name: str = "gemini-3.5-flash-lite",
        embedding_model: str = "models/gemini-embedding-001",
        temperature: float = 0.2,
    ):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables.")

        self.language = language
        self.response_language = response_language
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
            google_api_key=api_key,
        )
        self.embedding_model = embedding_model
        self.vector_store = None
        logger.info(
            f"VidGeniusAgent initialized. Video language: {language}, "
            f"response language: {response_language}"
        )

    def get_transcript(self, youtube_url: str) -> str:
        """Fetches transcript text for a YouTube video."""
        video_id = extract_video_id(youtube_url)
        transcript_list = YouTubeTranscriptApi().list(video_id)
        chosen = None
        if self.language:
            # Optional: a specific caption language was requested
            try:
                chosen = transcript_list.find_transcript([self.language])
            except Exception:
                logger.info(f"No '{self.language}' transcript; picking automatically.")

        if chosen is None:
            # Automatic: use whatever the video has (manual captions
            # come first, then auto-generated ones)
            available = list(transcript_list)
            if not available:
                raise ValueError("This video has no transcripts.")
            chosen = available[0]
            self.language = chosen.language_code

        transcript = chosen.fetch()
        full_text = " ".join([seg.text for seg in transcript])
        logger.info(f"Transcript fetched successfully ({chosen.language_code}).")
        time.sleep(1)
        return full_text

    def translate_transcript(self, transcript: str, target_language: str = "English") -> str:
        """Translate transcript into `target_language` using Gemini (optional step)."""
        prompt = ChatPromptTemplate.from_template("""
        You are an expert translator. Translate the following text into {target_language}
        with complete accuracy, keeping tone and style intact.
        Text:
        {transcript}
        """)
        chain = prompt | self.llm
        response = chain.invoke(
            {"transcript": transcript, "target_language": target_language}
        )
        logger.info(f"Transcript translated to {target_language}.")
        return response.text

    def get_important_topics(self, transcript: str) -> str:
        """Extract the 5 most important topics from the transcript."""
        prompt = ChatPromptTemplate.from_template("""
        Extract exactly 5 key topics from the following transcript.
        Format as a numbered list.
        Write your entire answer in {response_language}, regardless of the
        language of the transcript.
        Transcript:
        {transcript}
        """)
        chain = prompt | self.llm
        response = chain.invoke(
            {"transcript": transcript, "response_language": self.response_language}
        )
        return response.text

    def generate_notes(self, transcript: str) -> str:
        """Generate structured, concise notes."""
        prompt = ChatPromptTemplate.from_template("""
        You are an AI note-taker. Create bullet-point notes grouped under
        subheadings from the following transcript.
        Write the notes and the subheadings entirely in {response_language},
        regardless of the language of the transcript.
        Transcript:
        {transcript}
        """)
        chain = prompt | self.llm
        response = chain.invoke(
            {"transcript": transcript, "response_language": self.response_language}
        )
        return response.text

    def create_vector_store(self, transcript: str, chunk_size: int = 8000, overlap: int = 500):
        """Split transcript into chunks and store embeddings."""
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
        docs = splitter.create_documents([transcript])
        embeddings = GoogleGenerativeAIEmbeddings(model=self.embedding_model, transport="grpc")
        self.vector_store = Chroma.from_documents(docs, embeddings)
        logger.info("Vector store created successfully.")
        return self.vector_store

    def rag_answer(self, question: str) -> str:
        """Answer user query based on the stored context."""
        if not self.vector_store:
            raise RuntimeError("No vector store available. Please process the video first.")

        results = self.vector_store.similarity_search(question, k=4)
        context_text = "\n".join([r.page_content for r in results])

        prompt = ChatPromptTemplate.from_template("""
        You are a polite assistant answering based only on the provided context.
        Always write your answer in {response_language}, even if the context or
        the question is written in a different language.
        If the answer is not in the context, say (in {response_language}) that
        you don't know.
        Context:
        {context}
        Question:
        {question}
        Answer:
        """)

        chain = prompt | self.llm
        response = chain.invoke(
            {
                "context": context_text,
                "question": question,
                "response_language": self.response_language,
            }
        )
        return response.text
