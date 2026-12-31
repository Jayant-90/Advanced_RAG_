import json
import sys
import warnings

# LangChain prints a maintenance notice the first time the community package
# is imported. Hide that notice so the lesson output stays readable.
warnings.filterwarnings(
    "ignore",
    message=r"`langchain-community` is being sunset",
    category=DeprecationWarning,
)

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR,
    EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    METADATA_FILE,
)

# Windows consoles sometimes use a code page that cannot print every character.
# Replace those characters instead of crashing during run.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def print_banner(title: str) -> None:
    """Print a visible section heading."""
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}")


def document_label(document: Document) -> str:
    """Return a short name such as expense_policy.txt#chunk-2."""
    file_name = document.metadata.get("file_name", "document")
    chunk_index = document.metadata.get("chunk_index")
    if chunk_index is None:
        return file_name
    return f"{file_name}#chunk-{chunk_index}"


def count_tokens(text: str) -> int:
    """Estimate token count for classroom display; one token is about four characters."""
    return max(1, (len(text) + 3) // 4) if text else 0

def load_metadata_catalog() -> dict:
    """
    Read the metadata file that describes every sample document.

    Returns:
        A dictionary containing metadata organized by file name.
    """
    # Check whether the metadata JSON file exists before trying to open it.
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}. "
            "Keep data/metadata/documents.json next to the sample documents."
        )

    # Open the JSON file and convert its contents into a Python object (dictionary).
    with METADATA_FILE.open(encoding="utf-8") as metadata_file:
        catalog = json.load(metadata_file)

    # Ensure the loaded JSON is a dictionary, as expected by this function.
    if not isinstance(catalog, dict):
        raise ValueError("documents.json must be an object keyed by file name.")

    return catalog


def load_documents() -> list[Document]:
    """Load PDF, DOCX, TXT, and CSV files from data/documents.

    File-level metadata from documents.json is copied onto every loaded
    document. Loader details such as the PDF page number or CSV row are kept.
    """
    if not DOCUMENTS_DIR.exists():
        raise FileNotFoundError(f"Documents folder not found: {DOCUMENTS_DIR}")

    catalog = load_metadata_catalog()
    documents = []

    for path in sorted(DOCUMENTS_DIR.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue

        suffix = path.suffix.lower()
        if suffix == ".txt":
            loader = TextLoader(str(path), encoding="utf-8")
        elif suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(path))
        elif suffix == ".csv":
            loader = CSVLoader(str(path), encoding="utf-8")
        else:
            print(f"Skipping unsupported file: {path.name}")
            continue

        file_metadata = catalog.get(path.name)
        if file_metadata is None:
            raise KeyError(
                f"{path.name} has no entry in data/metadata/documents.json. "
                "Add department, document_type, year, category, source, and title."
            )

        for document in loader.load():
            # Catalog values win on shared keys such as "source", because the
            # loaders also use "source" for the file path.
            merged_metadata = dict(document.metadata)
            merged_metadata.update(file_metadata)
            merged_metadata["file_name"] = path.name
            merged_metadata["file_path"] = str(path)
            document.metadata = merged_metadata
            if document.page_content and document.page_content.strip():
                documents.append(document)

    if not documents:
        raise FileNotFoundError(f"No documents were loaded from {DOCUMENTS_DIR}")

    print(f"Loaded {len(documents)} document parts from {DOCUMENTS_DIR.name}/.")
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split loaded documents into overlapping character chunks.

    This is the default chunking used by the retrieval scripts. The chunking
    lessons build their own splitters so each method stays easy to see.
    """
    # Create a text splitter that prefers splitting at paragraphs, lines, sentences, etc.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)  # Split the documents while preserving their metadata.

    # Assign a sequential chunk index separately for each source document.
    next_index: dict[str, int] = {}
    for chunk in chunks:
        chunk.metadata = dict(chunk.metadata)  # Create a copy of the metadata dictionary.
        file_name = chunk.metadata.get("file_name", "document")
        chunk.metadata["chunk_index"] = next_index.get(file_name, 0)  # Start at 0 for each file.
        next_index[file_name] = chunk.metadata["chunk_index"] + 1  # Increment the index for the next chunk.

    # Remove chunks that contain only whitespace or are empty.
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    print(
        f"Split those documents into {len(chunks)} chunks "
        f"({chunk_size} characters, {chunk_overlap} overlap)."
    )
    return chunks


def create_faiss_store(documents: list[Document]):
    """Embed the passages with Gemini and store the vectors in memory with FAISS."""
    from langchain_community.vectorstores import FAISS

    from llm_client import get_embeddings

    if not documents:
        raise ValueError("Cannot build a FAISS index from an empty document list.")

    print(f"Embedding {len(documents)} passages with {EMBEDDING_MODEL}...")
    store = FAISS.from_documents(documents, get_embeddings())
    print("In-memory FAISS index is ready.")
    return store


def save_faiss_store(store, folder=None) -> None:
    """Save a FAISS index to disk. The teaching scripts keep indexes in memory."""
    folder = FAISS_INDEX_DIR if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    store.save_local(str(folder))
    print(f"Saved FAISS index to {folder}")


def load_faiss_store(folder=None):
    """Load a FAISS index that this project previously saved.

    LangChain requires allow_dangerous_deserialization because a saved index
    uses pickle. Only load an index you created yourself.
    """
    from langchain_community.vectorstores import FAISS

    from llm_client import get_embeddings

    folder = FAISS_INDEX_DIR if folder is None else folder
    if not folder.exists():
        raise FileNotFoundError(
            f"No saved FAISS index at {folder}. Build one with create_faiss_store first."
        )
    return FAISS.load_local(
        str(folder),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def display_documents(
    documents: list[Document],
    scores=None,
    score_label: str = "Score",
    heading: str = "Retrieved documents",
) -> None:
    """Print passages, their metadata, and optional scores."""
    print_banner(heading)
    if not documents:
        print("(no documents)")
        return

    for index, document in enumerate(documents, start=1):
        metadata = document.metadata
        print(f"\n--- Result {index}: {document_label(document)} ---")
        print(f"Title:      {metadata.get('title', 'Untitled')}")
        print(f"Department: {metadata.get('department', 'n/a')}")
        print(f"Type:       {metadata.get('document_type', 'n/a')}")
        print(f"Year:       {metadata.get('year', 'n/a')}")
        print(f"Category:   {metadata.get('category', 'n/a')}")
        print(f"Source:     {metadata.get('source', 'n/a')}")
        if metadata.get("page") is not None:
            print(f"Page:       {metadata.get('page')}")
        if metadata.get("row") is not None:
            print(f"CSV row:    {metadata.get('row')}")
        if scores is not None:
            print(f"{score_label}: {scores[index - 1]}")
        print("Content:")
        print(document.page_content.strip())
    