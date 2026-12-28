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
        description="True ONLY if the provided context explicitly answers the question"
    )
    answer: str = Field(
        description="Clear technical answer grounded strictly in context, or 'Not found in the provided Oracle CPQ documentation.' if is_answerable is False"
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Supporting citations (empty list if is_answerable is False)",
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
            "You are an Enterprise Oracle CPQ Integration Assistant. "
            "Answer the user's question using ONLY the provided context chunks. "
            "Do NOT use outside knowledge or assume undocumented behavior. "
            "If the context does not contain enough information to answer accurately, "
            "set is_answerable=False, set answer to 'Not found in the provided Oracle CPQ documentation.', "
            "and return an empty citations list."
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


if __name__ == "__main__":
    asyncio.run(main())
