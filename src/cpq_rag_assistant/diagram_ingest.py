import base64
import json
import os
import re
import struct
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()


class DiagramAnalysis(BaseModel):
    is_technical_diagram: bool = Field(
        description="True ONLY if the image is an architecture diagram, workflow chart, data flow, or UI screenshot with technical meaning. False for brand logos, icons, buttons, or decorative graphics."
    )
    title: str = Field(description="Short descriptive title of the diagram")
    markdown_description: str = Field(
        description="Detailed Markdown explanation of all components, directional arrows, system interactions, and labels shown in the diagram"
    )


def encode_image_base64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def get_png_dimensions(image_path: Path) -> tuple[int, int]:
    """Read PNG dimensions from its IHDR header without external imaging libraries."""
    with image_path.open("rb") as image_file:
        header = image_file.read(24)

    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG image: {image_path}")
    return struct.unpack(">II", header[16:24])


def extract_page_from_filename(filename: str) -> int:
    """Extracts page number from pymupdf4llm filenames like '...pdf-10-0.png'."""
    match = re.search(r"\.pdf-(\d+)-\d+\.", filename)
    return int(match.group(1)) if match else 1


def process_diagrams(
    image_dir: Path,
    chunks_path: Path,
    min_width: int = 150,
    min_height: int = 150,
) -> None:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    existing_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    # Remove any previously generated diagram chunks so re-runs stay idempotent
    base_chunks = [c for c in existing_chunks if not c["chunk_id"].endswith("_diag")]

    diagram_chunks = []
    image_files = sorted(image_dir.glob("*.png"))
    print(f"Inspecting {len(image_files)} deduplicated images in {image_dir}...")

    for img_path in image_files:
        # Stage 1: Fast local dimension filter (drops play buttons / small icons)
        width, height = get_png_dimensions(img_path)

        if width < min_width or height < min_height:
            print(f"  [SKIP - Too Small ({width}x{height})] {img_path.name}")
            continue

        # Stage 2: Vision LLM classification + structured Markdown extraction
        b64_img = encode_image_base64(img_path)
        response = client.beta.chat.completions.parse(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an Enterprise Technical Documentation Analyst. "
                        "Classify whether the image is a meaningful technical diagram/workflow "
                        "or merely a logo/icon. If it is a technical diagram, transcribe every box, "
                        "arrow, actor, and data flow into structured Markdown."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Analyze this image extracted from the Oracle CPQ guide:"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                        },
                    ],
                },
            ],
            response_format=DiagramAnalysis,
            temperature=0.0,
        )
        analysis = response.choices[0].message.parsed

        if analysis is None:
            print(f"  [SKIP - No Analysis Returned] {img_path.name}")
            continue

        if not analysis.is_technical_diagram:
            print(f"  [SKIP - Logo/Decorative] {img_path.name} ({analysis.title})")
            continue

        page_num = extract_page_from_filename(img_path.name)
        chunk_id = f"p{page_num}_diag"
        diagram_text = (
            f"### [DIAGRAM] {analysis.title} (Source Image: {img_path.name})\n\n"
            f"{analysis.markdown_description}"
        )
        diagram_chunks.append(
            {
                "chunk_id": chunk_id,
                "page": page_num,
                "section": f"Diagram: {analysis.title}",
                "text": diagram_text,
            }
        )
        print(f"  [INDEXED] {img_path.name} -> {chunk_id} (Page {page_num}): {analysis.title}")

    updated_chunks = base_chunks + diagram_chunks
    chunks_path.write_text(json.dumps(updated_chunks, indent=2), encoding="utf-8")
    print(f"\nSaved {len(updated_chunks)} total chunks ({len(diagram_chunks)} diagram chunk) -> {chunks_path}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    process_diagrams(
        image_dir=base_dir / "data" / "images",
        chunks_path=base_dir / "data" / "chunks.json",
    )
