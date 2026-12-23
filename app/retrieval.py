"""Load help docs, split them by heading, and search them three ways."""
import hashlib
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app import config

STOPWORDS = set(
    "a an and are as at be but by can did do does for from had has have how i if in is it "
    "its me my of on or so that the this to was we what when will with you your".split()
)


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "returns#return-window"
    title: str
    text: str


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def load_chunks(docs_dir=config.DOCS_DIR) -> list[Chunk]:
    """One chunk per '## heading', so every citation points at a real section."""
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        doc_title = raw.splitlines()[0].lstrip("# ").strip()
        for section in re.split(r"^## ", raw, flags=re.M)[1:]:
            heading, _, body = section.partition("\n")
            chunks.append(
                Chunk(
                    id=f"{path.stem}#{slugify(heading)}",
                    title=f"{doc_title}: {heading.strip()}",
                    text=body.strip(),
                )
            )
    return chunks


class Retriever:
    def __init__(self, chunks=None, embedding_function=None):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.by_id = {c.id: c for c in self.chunks}
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in self.chunks])
        self._embedding_function = embedding_function
        self._collection = None

    def _vectors(self):
        """Build the vector index on first use. The name includes a hash of the
        docs, so editing a doc triggers a rebuild automatically."""
        if self._collection is None:
            import chromadb

            if self._embedding_function is None:
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                self._embedding_function = DefaultEmbeddingFunction()
                client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
            else:
                client = chromadb.EphemeralClient()
            digest = hashlib.sha256(repr(self.chunks).encode()).hexdigest()[:16]
            col = client.get_or_create_collection(
                f"docs-{digest}",
                embedding_function=self._embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            if col.count() != len(self.chunks):
                col.upsert(
                    ids=[c.id for c in self.chunks],
                    documents=[f"{c.title}\n{c.text}" for c in self.chunks],
                )
            self._collection = col
        return self._collection

    def _bm25_ids(self, query: str, n: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(scores, self.chunks), key=lambda p: -p[0])
        return [c.id for score, c in ranked[:n] if score > 0]

    def _vector_ids(self, query: str, n: int) -> list[str]:
        n = min(n, len(self.chunks))
        return self._vectors().query(query_texts=[query], n_results=n)["ids"][0]

    def search(self, query: str, k: int = config.TOP_K, mode: str | None = None) -> list[Chunk]:
        mode = mode or config.RETRIEVAL_MODE
        if mode == "bm25":
            ids = self._bm25_ids(query, k)
        elif mode == "vector":
            ids = self._vector_ids(query, k)
        elif mode == "hybrid":
            # Reciprocal rank fusion: merges by rank, because BM25 scores and
            # cosine distances are on different scales and can't be added.
            fused: dict[str, float] = {}
            for ranking in (self._bm25_ids(query, 10), self._vector_ids(query, 10)):
                for rank, cid in enumerate(ranking):
                    fused[cid] = fused.get(cid, 0) + 1 / (60 + rank + 1)
            ids = sorted(fused, key=fused.get, reverse=True)[:k]
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        return [self.by_id[i] for i in ids]
