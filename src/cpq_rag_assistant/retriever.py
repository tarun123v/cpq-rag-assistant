import json
import os
import re
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

load_dotenv()


def tokenize(text: str) -> list[str]:
    """Simple tokenizer that preserves underscores in Oracle field names."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class HybridRetriever:
    def __init__(self, chunks_path: Path, chroma_dir: Path):
        self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}

        # Configure OpenAI or Ollama backup client for embeddings
        self.use_ollama = os.getenv("USE_OLLAMA", "false").lower() == "true"
        if self.use_ollama:
            self.client = OpenAI(
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                api_key="ollama",
            )
            self.embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        else:
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.embed_model = "text-embedding-3-small"

        # 1. Initialize persistent ChromaDB collection
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(  # type: ignore[attr-defined]
            path=str(chroma_dir)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="oracle_cpq_guide"
        )

        # 2. Build in-memory BM25 keyword index
        tokenized_corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.embed_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def build_vector_index(self) -> None:
        """Embeds all chunks and stores them in ChromaDB (run once)."""
        if self.collection.count() == len(self.chunks):
            print(f"Vector index already contains {self.collection.count()} chunks.")
            return

        print(f"Embedding {len(self.chunks)} chunks using {self.embed_model}...")
        ids = [c["chunk_id"] for c in self.chunks]
        documents = [c["text"] for c in self.chunks]
        metadatas = [{"page": c["page"], "section": c["section"]} for c in self.chunks]
        embeddings = self._embed_texts(documents)

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        print("Vector index built and persisted to disk!")

    def search(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict]:
        """Runs Vector + BM25 search and merges results via Reciprocal Rank Fusion."""
        candidate_k = min(20, len(self.chunks))

        # 1. Dense Vector Search
        query_emb = self._embed_texts([query])[0]
        vec_res = self.collection.query(
            query_embeddings=[query_emb],
            n_results=candidate_k,
        )
        vector_ids = vec_res["ids"][0]

        # 2. Sparse BM25 Keyword Search
        scores = self.bm25.get_scores(tokenize(query))
        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:candidate_k]
        bm25_ids = [self.chunks[i]["chunk_id"] for i in ranked_indices]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = {}
        for rank, cid in enumerate(vector_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        sorted_cids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )[:top_k]

        results = []
        for cid in sorted_cids:
            chunk = self.chunk_map[cid].copy()
            chunk["rrf_score"] = round(rrf_scores[cid], 4)
            results.append(chunk)
        return results


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    retriever = HybridRetriever(
        chunks_path=base_dir / "data" / "chunks.json",
        chroma_dir=base_dir / "data" / "chroma_db",
    )
    retriever.build_vector_index()

    test_query = "ORA_MOO_REVN_RECONCILE_FROM_SO"
    hits = retriever.search(test_query, top_k=3)
    print(f"\nTop 3 Hybrid RRF Hits for '{test_query}':")
    for h in hits:
        print(f"- {h['chunk_id']} (Page {h['page']}) | RRF: {h['rrf_score']}")
