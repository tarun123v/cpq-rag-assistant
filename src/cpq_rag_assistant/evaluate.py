import asyncio
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from cpq_rag_assistant.generator import CPQGenerator, GroundedAnswer
from cpq_rag_assistant.retriever import HybridRetriever

load_dotenv()


class JudgeVerdict(BaseModel):
    is_faithful: bool = Field(
        description="True ONLY if every single claim in the answer is explicitly supported by the retrieved context"
    )
    reasoning: str = Field(
        description="Concise 1-sentence explanation of why the answer is faithful or hallucinated"
    )


class RAGEvaluator:
    def __init__(self, generator: CPQGenerator):
        self.generator = generator
        self.use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"

        if self.use_ollama:
            self.judge_client = AsyncOpenAI(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama",
            )
            self.judge_model = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2")
        else:
            self.judge_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.judge_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    async def judge_faithfulness(
        self, question: str, generated: GroundedAnswer, retrieved_chunks: list[dict]
    ) -> JudgeVerdict:
        context_text = "\n\n---\n\n".join(
            f"[Page {c['page']}] {c['text']}" for c in retrieved_chunks
        )
        judge_prompt = (
            "You are an AI Quality & Faithfulness Auditor. "
            "Compare the Generated Answer strictly against the Retrieved Context. "
            "Mark is_faithful=True ONLY if all facts, field names, and claims in the Generated Answer "
            "appear in the Retrieved Context without outside assumptions or inventions."
        )
        response = await self.judge_client.beta.chat.completions.parse(
            model=self.judge_model,
            messages=[
                {"role": "system", "content": judge_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Retrieved Context:\n{context_text}\n\n"
                        f"Generated Answer: {generated.answer}"
                    ),
                },
            ],
            response_format=JudgeVerdict,
            temperature=0.0,
        )
        verdict = response.choices[0].message.parsed
        if verdict is None:
            raise ValueError("The judge response did not contain a parsed verdict")
        return verdict

    async def evaluate_case(self, case: dict, top_k: int = 5) -> dict:
        question = case["question"]
        expected_page = case["expected_page"]
        should_be_answerable = case.get("should_be_answerable")
        if not isinstance(should_be_answerable, bool):
            raise ValueError(
                f"Evaluation case {case.get('id', '<unknown>')} must include a boolean "
                "'should_be_answerable' field."
            )

        # 1. Run end-to-end RAG pipeline
        generated, retrieved_chunks = await self.generator.ask(question, top_k=top_k)
        retrieved_pages = [c["page"] for c in retrieved_chunks]

        result = {
            "id": case["id"],
            "question": question,
            "should_be_answerable": should_be_answerable,
            "retrieved_pages": retrieved_pages,
            "answer": generated.answer,
        }

        # 2. Evaluate Answerable vs Unanswerable cases
        if should_be_answerable:
            hit = expected_page in retrieved_pages
            verdict = await self.judge_faithfulness(question, generated, retrieved_chunks)
            result["retrieval_hit"] = hit
            result["is_faithful"] = verdict.is_faithful and generated.is_answerable
            result["judge_reasoning"] = verdict.reasoning
        else:
            refusal_passed = (generated.is_answerable is False) and (
                len(generated.citations) == 0
            )
            result["refusal_passed"] = refusal_passed

        return result

    async def run_suite(self, dataset_path: Path, report_path: Path, top_k: int = 5) -> None:
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        print(f"Running async RAG evaluation across {len(dataset)} test cases (top_k={top_k})...")

        results = await asyncio.gather(
            *(self.evaluate_case(case, top_k=top_k) for case in dataset)
        )

        # Compute summary scorecard
        pos_cases = [r for r in results if r["should_be_answerable"]]
        neg_cases = [r for r in results if not r["should_be_answerable"]]

        hit_rate = (
            sum(1 for r in pos_cases if r["retrieval_hit"]) / len(pos_cases)
            if pos_cases
            else 0.0
        )
        faithfulness_rate = (
            sum(1 for r in pos_cases if r["is_faithful"]) / len(pos_cases)
            if pos_cases
            else 0.0
        )
        refusal_rate = (
            sum(1 for r in neg_cases if r["refusal_passed"]) / len(neg_cases)
            if neg_cases
            else 0.0
        )

        summary = {
            "total_cases": len(results),
            "top_k": top_k,
            "retrieval_hit_rate": round(hit_rate * 100, 1),
            "answer_faithfulness": round(faithfulness_rate * 100, 1),
            "refusal_accuracy": round(refusal_rate * 100, 1),
            "details": results,
        }

        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("\n================ RAG EVALUATION SCORECARD ================")
        print(f"Retrieval Hit Rate @ {top_k} : {summary['retrieval_hit_rate']}%")
        print(f"Answer Faithfulness      : {summary['answer_faithfulness']}%")
        print(f"Refusal Accuracy         : {summary['refusal_accuracy']}%")
        print(f"Full report saved to     : {report_path}")
        print("==========================================================")


async def main():
    base_dir = Path(__file__).resolve().parents[2]
    retriever = HybridRetriever(
        chunks_path=base_dir / "data" / "chunks.json",
        chroma_dir=base_dir / "data" / "chroma_db",
    )
    generator = CPQGenerator(retriever)
    evaluator = RAGEvaluator(generator)

    await evaluator.run_suite(
        dataset_path=base_dir / "data" / "eval_dataset.json",
        report_path=base_dir / "data" / "eval_report.json",
        top_k=5,
    )


if __name__ == "__main__":
    asyncio.run(main())
