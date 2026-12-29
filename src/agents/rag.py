from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .emails import gmail

STORE_FILE = Path(".vectors.json")


class LocalEmbeddings(Embeddings):
    """Ultra-fast quantized ONNX embeddings (17MB model, 0 API cost)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        self._model_name = model
        self._model: TextEmbedding | None = None

    @property
    def model(self) -> TextEmbedding:
        # Lazy load: loading the vector store alone should not boot ONNX.
        if self._model is None:
            # threads=None lets ONNX use all CPU cores automatically
            self._model = TextEmbedding(
                model_name=self._model_name, threads=os.cpu_count()
            )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # batch_size=64 vectorizes chunks in parallel instead of 1-by-1
        return [v.tolist() for v in self.model.embed(texts, batch_size=64)]

    def embed_query(self, text: str) -> list[float]:
        # next() avoids building a full list for a single query
        return next(self.model.embed([text])).tolist()


@lru_cache(maxsize=1)
def store() -> InMemoryVectorStore:
    emb = LocalEmbeddings()
    if STORE_FILE.exists():
        return InMemoryVectorStore.load(str(STORE_FILE), emb)
    return InMemoryVectorStore(emb)


# Larger chunks (1200 chars) = 35% fewer chunks to embed + better email context per hit
_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=100)


def index_emails(query: str = "in:inbox", n: int = 10) -> int:
    """Fetch only unindexed email IDs from Gmail, batch-download, and embed."""
    vector_store = store()
    existing_ids = set(vector_store.store.keys())

    # 1. Fetch lightweight IDs first (1 tiny API call) & filter BEFORE downloading bodies
    svc = gmail._service()
    res = (
        svc.users()
        .messages()
        .list(userId="me", q=query, maxResults=n, fields="messages(id)")
        .execute()
    )
    new_ids = [
        m["id"]
        for m in res.get("messages", [])
        if f"{m['id']}:0" not in existing_ids
    ]

    if not new_ids:
        return 0

    # 2. Batch-download ONLY the brand new emails in a single HTTP request.
    # Cached full emails (e.g. from read_email/check_inbox) cost zero Gmail quota.
    fetched = {e["id"]: e for e in gmail.fetch_messages(new_ids, metadata_only=False)}

    # 3. Split & cap body length (4,000 chars max per email stops newsletter spam from bloating .vectors.json)
    docs, ids = [], []
    for mid in new_ids:
        e = fetched.get(mid)
        if not e:
            continue
        text = (
            f"From: {e['from']}\nSubject: {e['subject']}\nDate:"
            f" {e['date']}\n\n{e['body'][:4000]}"
        )
        meta = {k: e[k] for k in ("id", "from", "subject", "date")}
        for i, chunk in enumerate(_splitter.split_text(text)):
            docs.append(Document(page_content=chunk, metadata=meta))
            ids.append(f"{mid}:{i}")

    if docs:
        vector_store.add_documents(docs, ids=ids)
        vector_store.dump(str(STORE_FILE))
    return len(fetched)


def has_documents() -> bool:
    """True when at least one email chunk is indexed (does not load embeddings)."""
    return bool(store().store)


@lru_cache(maxsize=64)
def _cached_search(question: str, k: int, store_size: int) -> tuple[Document, ...]:
    return tuple(store().similarity_search(question, k=k))


def search(question: str, k: int = 4) -> list[Document]:
    # Cache repeated identical searches until new emails are added (store_size changes)
    return list(_cached_search(question, k, len(store().store)))