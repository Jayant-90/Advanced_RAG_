import re
import sys
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHUNK_OVERLAP, CHUNK_SIZE
from rag_utils import load_documents, print_banner

# Match Markdown headings from level 1 (#) to level 3 (###).
# Example matches: "# Introduction", "## Setup", "### Configuration"
HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")



def sections_from_markdown(text: str) -> list[dict]:
    """
    Split Markdown text into sections based on headings.

    Returns:
        A list of dictionaries containing each section's title, heading path, and body.
    """
    sections = []
    heading_stack: list[str] = []  # Track headings at different levels (H1, H2, H3).
    title = "Introduction"  # Default title for content before the first heading.
    path = "Introduction"
    buffer: list[str] = []  # Temporarily collect lines belonging to the current section.

    def save_section() -> None:
        body = "\n".join(buffer).strip()  # Combine buffered lines into one section body.
        if body:
            sections.append({"title": title, "path": path, "body": body})

    for line in text.splitlines():  # Process the Markdown document one line at a time.
        match = HEADING_PATTERN.match(line)
        if match is None:
            buffer.append(line)  # If it's not a heading, add it to the current section.
            continue

        save_section()  # Save the content collected before encountering the new heading.
        buffer = []  # Start a fresh buffer for the next section.
        level = len(match.group(1))  # Determine heading level from the number of # symbols.
        title = match.group(2).strip()
        heading_stack = heading_stack[: level - 1]  # Remove headings from deeper/previous levels.
        heading_stack.append(title)  # Add the current heading to the hierarchy.
        path = " > ".join(heading_stack)  # Build a hierarchical path, e.g. HR > Leave > Annual Leave.

    save_section()  # Save the final section after the loop finishes.
    return sections

def chunks_for_section(section: dict, splitter: RecursiveCharacterTextSplitter) -> list[str]:
    """Keep the heading on every piece of a section."""
    body_pieces = splitter.split_text(section["body"])
    chunks = []
    for piece in body_pieces:
        chunks.append(f"Section: {section['path']}\n\n{piece.strip()}")
    return chunks


def demonstrate(documents, file_name: str) -> None:
    # Select only the documents whose metadata contains the requested file name.
    selected = [
        document
        for document in documents
        if document.metadata.get("file_name") == file_name
    ]
    if not selected:
        raise FileNotFoundError(f"{file_name} was not loaded.")

    text = selected[0].page_content  # Extract the actual text content from the selected document.
    sections = sections_from_markdown(text)  # Identify sections using the document's heading structure.

    # Create a splitter to break large sections into smaller chunks if needed.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # Prefer splitting at paragraphs, then lines, sentences, etc.
    )

    print_banner(file_name)
    print(f"Sections found: {len(sections)}")
    for section in sections:
        print(f"- {section['path']} ({len(section['body'])} characters)")

    print_banner(f"Structure-aware chunks for {file_name}")
    chunk_number = 0
    for section in sections:
        for chunk in chunks_for_section(section, splitter):  # Split each section without mixing different sections.
            chunk_number += 1
            print(f"\n--- Chunk {chunk_number} ({len(chunk)} characters) ---")
            print(chunk)  # Display the chunk so we can inspect the final output.
    print(f"\nTotal structure-aware chunks: {chunk_number}")


def main() -> None:
    print_banner("Structure-aware chunking")
    print(
        "This script does not call the Gemini API. It reads markdown headings "
        "in the text files. PDF and DOCX heading styles are not detected here. "
        "Convert those files to text that keeps headings before using this splitter."
    )
    documents = load_documents()
    demonstrate(documents, "hr_leave_policy.txt")
    # demonstrate(documents, "it_security_policy.txt")


if __name__ == "__main__":
    main()
