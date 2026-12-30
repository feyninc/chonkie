# Migrating from Chonkie v1.x to v2.0

Chonkie 2.0 is a clean rewrite centered on a small (~139 KB), fast, formally verified Rust core with native bindings for Python, JS/TS, Rust, CLI, HTTP server, and Docker.

If your project depends on v1.x integrations or pipelines and you aren't ready to migrate, v1.7 remains available on PyPI and on the [`v1.7`](https://github.com/feyninc/chonkie/tree/v1.7) branch:

```bash
pip install "chonkie<2"
```

## What's New in 2.0

- **One Rust core, every language:** Python (`pip install chonkie`), JS/TS (`npm install chonkie`), Rust (`cargo add chonkie`), CLI (`cargo install chonkie-cli`), HTTP server, and Docker all produce identical chunks.
- **Four focused chunkers:** `TokenChunker`, `SentenceChunker`, `RecursiveChunker`, and `CodeChunker`.
- **Structural `CodeChunker` with zero C grammars:** Built-in specs for 12 languages + `auto` + custom `LanguageSpec`, enclosing scope `context`, and 1-based `start_line` / `end_line`.
- **Zero-dependency `Visualizer`:** 24-bit ANSI terminal output and standalone HTML across Python, JS/TS, Rust, and CLI (`--format ansi|html`).
- **Stricter correctness:** Zero dropped whitespace/delimiters, exact Unicode offsets in every language, validated overlap, and Verus formal verification (`43 verified, 0 errors`).

## What Was Removed (and Why)

Chonkie 2.0 focuses strictly on chunking. The following v1 modules were removed:

- Semantic, neural, slumber, late, table, and `FastChunker` (replaced by the Rust core's four chunkers).
- Pipelines, chefs, fetchers, refineries, embeddings, handshakes, porters, genies, and the cloud client.

Most teams and coding agents work directly with their vector DB and embedding SDKs anyway. A Chonkie chunk is just plain data (`text`, `start_index`, `end_index`, `token_count`) — wiring it directly into Qdrant, pgvector, Pinecone, or any embedding API takes ~10 lines of standard code with zero wrapper lock-in.

## Direct Integration Recipes (No Wrapper Needed)

### Replacing `QdrantHandshake` (Chonkie + OpenAI + Qdrant)

```python
import uuid
from chonkie import RecursiveChunker
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

chunker = RecursiveChunker(chunk_size=512)
chunks = chunker(open("document.md").read())

# Embed directly with your provider's SDK
openai = OpenAI()
vectors = [
    d.embedding
    for d in openai.embeddings.create(
        model="text-embedding-3-small",
        input=[c.text for c in chunks],
    ).data
]

# Upsert directly into Qdrant
qdrant = QdrantClient(":memory:")  # or QdrantClient(url="http://localhost:6333")
qdrant.recreate_collection(
    collection_name="docs",
    vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
)
qdrant.upsert(
    collection_name="docs",
    points=[
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={
                "text": c.text,
                "start_index": c.start_index,
                "end_index": c.end_index,
                "token_count": c.token_count,
            },
        )
        for c, vec in zip(chunks, vectors)
    ],
)
```

### Replacing `Pipeline` + `FileFetcher` + `TextChef`

```python
from pathlib import Path
from chonkie import RecursiveChunker

chunker = RecursiveChunker(chunk_size=512)
files = list(Path("docs").rglob("*.md"))
all_chunks = chunker([p.read_text(encoding="utf-8") for p in files])
```

### Replacing `CodeChunker` (Now with Scope Context & Line Numbers)

```python
from chonkie import CodeChunker

chunker = CodeChunker(language="python", chunk_size=512)
for c in chunker.chunk_with_context(Path("app.py").read_text()):
    print(f"L{c.start_line}-{c.end_line} {c.context} ({c.token_count} tok)")
```

### Replacing `OverlapRefinery`

Pass `chunk_overlap` directly to `TokenChunker`, `SentenceChunker`, or `CodeChunker` (integer tokens or a float fraction in `(0, 1)`):

```python
from chonkie import SentenceChunker

chunker = SentenceChunker(chunk_size=512, chunk_overlap=0.1)
chunks = chunker("Your long prose...")
```

### Replacing `Visualizer`

The `Visualizer` is built into the Rust core with zero extra dependencies:

```python
from chonkie import RecursiveChunker, Visualizer

chunks = RecursiveChunker(chunk_size=128)("Your text here...")
Visualizer("pastel").print(chunks)
Visualizer("pastel").save("chunks.html", chunks)
```
