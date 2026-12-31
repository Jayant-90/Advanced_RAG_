import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from config import CHAT_MODEL, EMBEDDING_MODEL, PROJECT_ROOT

# Load the project .env even when the terminal is not sitting in the project root.
load_dotenv(PROJECT_ROOT / ".env")


def require_gemini_api_key() -> str:
    """Return the API key or raise a short message that explains how to set it."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise RuntimeError(
            "Google Gemini API key not found.\n"
            "1. In the project root, copy .env.example to a new file named .env\n"
            "2. Open .env and replace your_google_api_key_here with your real key.\n"
            "3. Save the file and run the script again from the project root.\n"
            "The key is read from the environment. It is never written into the Python files."
        )
    return api_key


def get_chat_model() -> ChatGoogleGenerativeAI:
    """Create the shared chat model.

    Temperature is set to zero so answers stay stable from one classroom run
    to the next.
    """
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0,
        api_key=require_gemini_api_key(),
        max_tokens=1000,
    )


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the shared embedding model used by FAISS and semantic chunking."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=require_gemini_api_key(),
    )

def message_text(message) -> str:
    """
    Read plain text from a LangChain chat response.

    Newer chat models sometimes return a list of content blocks instead of a
    single string. This helper accepts both shapes.
    """
    # Extract the message's content attribute, or use the object itself if it has no content attribute.
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()  # Return the text after removing leading/trailing whitespace.

    pieces = []  # Collect text from different content blocks.
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                pieces.append(block)  # Add the block directly if it's already a string.
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""  # Extract text from a dictionary block.
                if text:
                    pieces.append(str(text))
            else:
                text = getattr(block, "text", "")  # Try extracting text from an object-based content block.
                if text:
                    pieces.append(str(text))
    return "\n".join(pieces).strip()  # Combine all extracted text blocks into one string.


def chat(prompt: str) -> str:
    """Send one prompt to the chat model and return the reply text."""
    response = get_chat_model().invoke(prompt)
    text = message_text(response)
    if not text:
        raise RuntimeError(
            "The model returned an empty response. Check the API key and run the script again."
        )
    return text
