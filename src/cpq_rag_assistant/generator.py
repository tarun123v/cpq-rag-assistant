import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from cpq_rag_assistant.retriever import HybridRetriever

load_dotenv()


class Citation(BaseModel):
    chunk_id: str = Field(description="Exact chunk_id from the context, e.g. p58_c1")
    page: int = Field(description="PDF page number from the context")
    quote: str = Field(description="Short verbatim phrase supporting the answer")


class GroundedAnswer(BaseModel):
    is_answerable: bool = Field(
        description=(
            "True if the provided context (including text, tables, or diagram descriptions) "
            "contains information that answers or explains the question; False ONLY when "
            "the topic is completely absent from the context."
        )
    )
    answer: str = Field(
        description=(
            "Clear technical answer grounded in the retrieved context, or "
            "'Not found in the provided Oracle CPQ documentation.' if is_answerable is False"
        )
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Supporting citations from the retrieved chunks (empty list if is_answerable is False)",
    )



class CPQGenerator:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"

        if self.use_ollama:
            self.client = AsyncOpenAI(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama",
            )
            self.model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
        else:
            self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    def _format_context(self, chunks: list[dict]) -> str:
        blocks = []
        for c in chunks:
            blocks.append(
                f"[chunk_id: {c['chunk_id']} | page: {c['page']} | section: {c['section']}]\n{c['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    async def ask(self, question: str, top_k: int = 5) -> tuple[GroundedAnswer, list[dict]]:
        # 1. Retrieve top-k hybrid chunks
        retrieved_chunks = self.retriever.search(question, top_k=top_k)
        context_block = self._format_context(retrieved_chunks)

        system_prompt = (
            "You are an Oracle Sales and Oracle CPQ integration assistant.\n"
            "Answer the user's question using ONLY the provided context chunks.\n"
            "- If the context contains relevant details, steps, mappings, or diagram descriptions that answer the question (even if phrased differently than the question), synthesize a clear, accurate answer and set is_answerable=True with exact citations.\n"
            "- Only set is_answerable=False (with answer=\"Not found in the provided Oracle CPQ documentation.\") when the context genuinely does not address the topic at all.\n"
            "- If the user uses slightly different wording or synonyms, answer using the exact terminology and facts found in the provided PDF context rather than refusing."
        )


        # 2. Generate structured Pydantic output
        response = await self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {question}",
                },
            ],
            response_format=GroundedAnswer,
            temperature=0.0,
        )
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError("The model returned no parsed response.")
        parsed = verify_citations(parsed, retrieved_chunks)
        return parsed, retrieved_chunks


async def main():
    base_dir = Path(__file__).resolve().parents[2]
    retriever = HybridRetriever(
        chunks_path=base_dir / "data" / "chunks.json",
        chroma_dir=base_dir / "data" / "chroma_db",
    )
    generator = CPQGenerator(retriever)

    # Test 1: Answerable Oracle CPQ question
    q1 = "What is the purpose of ORA_MOO_REVN_RECONCILE_FROM_SO?"
    # Test 2: Unanswerable out-of-scope question (tests refusal guardrail)
    q2 = "How do I configure SAP S/4HANA tax webhooks in Oracle CPQ?"

    for q in [q1, q2]:
        print(f"\n=== Question: {q} ===")
        result, _ = await generator.ask(q, top_k=4)
        print(result.model_dump_json(indent=2))

def verify_citations(response, retrieved_chunks: list[dict]):
    """Strip any citation whose chunk ID or page number was not in retrieved_chunks."""
    if not response.is_answerable:
        response.citations = []
        return response

    valid_ids = {str(c.get("id") or c.get("chunk_id")) for c in retrieved_chunks}
    valid_pages = {
        int(c.get("page") or c.get("metadata", {}).get("page"))
        for c in retrieved_chunks
        if (c.get("page") or c.get("metadata", {}).get("page")) is not None
    }

    verified = []
    for cite in response.citations:
        cite_id = getattr(cite, "chunk_id", None) or getattr(cite, "id", None)
        cite_page = getattr(cite, "page", None) or getattr(cite, "page_number", None)

        id_ok = (str(cite_id) in valid_ids) if cite_id is not None else True
        page_ok = (int(cite_page) in valid_pages) if cite_page is not None else True

        if id_ok and page_ok:
            verified.append(cite)

    response.citations = verified
    if not response.citations:
        response.is_answerable = False
        response.answer = "I could not verify supporting citations in the retrieved CPQ guide."
    return response


if __name__ == "__main__":
    asyncio.run(main())
