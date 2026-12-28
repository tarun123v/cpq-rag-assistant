import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast
import pymupdf4llm
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str = Field(description="Unique ID like p10_c1")
    page: int = Field(description="1-based PDF page number")
    section: str = Field(description="Nearest Markdown heading")
    text: str = Field(description="Markdown content of the chunk")


def split_markdown_by_headers(
    md_text: str, page_num: int, max_chars: int = 2500
) -> list[DocumentChunk]:
    """Splits a single page's Markdown by headings while keeping tables intact."""
    lines = md_text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_header = "General"
    current_lines: list[str] = []

    for line in lines:
        # Detect Markdown headings (#, ##, ###)
        if re.match(r"^#{1,3}\s+", line.strip()):
            if current_lines:
                sections.append((current_header, current_lines))
                current_lines = []
            current_header = line.strip().lstrip("#").strip()
        current_lines.append(line)

    if current_lines:
        sections.append((current_header, current_lines))

    chunks: list[DocumentChunk] = []
    chunk_counter = 1

    for header, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue

        # If a section is small enough, keep it whole (preserves tables!)
        if len(body) <= max_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"p{page_num}_c{chunk_counter}",
                    page=page_num,
                    section=header,
                    text=body,
                )
            )
            chunk_counter += 1
        else:
            # Split oversized sections by double-newline paragraphs
            paragraphs = body.split("\n\n")
            buffer = ""
            for para in paragraphs:
                if len(buffer) + len(para) + 2 > max_chars and buffer:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"p{page_num}_c{chunk_counter}",
                            page=page_num,
                            section=header,
                            text=buffer.strip(),
                        )
                    )
                    chunk_counter += 1
                    buffer = para
                else:
                    buffer = f"{buffer}\n\n{para}" if buffer else para

            if buffer.strip():
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"p{page_num}_c{chunk_counter}",
                        page=page_num,
                        section=header,
                        text=buffer.strip(),
                    )
                )
                chunk_counter += 1

    return chunks


def deduplicate_images(image_dir: Path) -> tuple[dict[str, str], list[Path]]:
    images_by_hash: dict[str, Path] = {}
    replacements: dict[str, str] = {}
    duplicate_paths: list[Path] = []

    for image_path in sorted(image_dir.iterdir()):
        if not image_path.is_file():
            continue

        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        canonical_path = images_by_hash.setdefault(image_hash, image_path)
        if image_path != canonical_path:
            replacements[image_path.name] = canonical_path.name
            duplicate_paths.append(image_path)

    return replacements, duplicate_paths


def run_ingestion(pdf_path: Path, output_json: Path, image_dir: Path) -> None:
    image_dir.mkdir(parents=True, exist_ok=True)
    print(f"Parsing {pdf_path.name} to Markdown (and extracting images)...")

    # page_chunks=True returns a list of dicts, one per PDF page
    pages = cast(
        list[dict[str, Any]],
        pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=True,
            write_images=True,
            image_path=str(image_dir),
        ),
    )
    image_replacements, duplicate_image_paths = deduplicate_images(image_dir)

    all_chunks: list[DocumentChunk] = []
    for page_data in pages:
        # pymupdf4llm metadata uses 1-based 'page' (or 0-based depending on version)
        meta = page_data.get("metadata", {})
        page_num = meta.get("page", 0)
        if page_num == 0 and "page_number" in meta:
            page_num = meta["page_number"]

        md_text = page_data.get("text", "")
        for duplicate_name, canonical_name in image_replacements.items():
            md_text = md_text.replace(duplicate_name, canonical_name)
        page_chunks = split_markdown_by_headers(md_text, page_num=page_num)
        all_chunks.extend(page_chunks)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps([c.model_dump() for c in all_chunks], indent=2),
        encoding="utf-8",
    )
    for duplicate_path in duplicate_image_paths:
        duplicate_path.unlink()

    print(f"Done! Created {len(all_chunks)} chunks -> {output_json}")
    if duplicate_image_paths:
        print(f"Removed {len(duplicate_image_paths)} duplicate images.")
    print(f"Extracted images saved to -> {image_dir}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    pdf_file = base_dir / "data" / "integrating-oracle-sales-with-oracle-cpq.pdf"
    chunks_file = base_dir / "data" / "chunks.json"
    images_folder = base_dir / "data" / "images"

    run_ingestion(pdf_file, chunks_file, images_folder)
