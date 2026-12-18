import json
import re
import time

from src.db import CONFIG, connect
from src.model import embed, event


def vector(value):
    return json.dumps(value)


async def index(client):
    with connect() as db:
        docs = db.execute("SELECT data FROM knowledge WHERE data->>'status' = 'current' AND data->>'scope' = 'public'").fetchall()
    chunks = []
    size = CONFIG["retrieval"]["chunk_size"]
    step = size - CONFIG["retrieval"]["chunk_overlap"]
    if step <= 0:
        raise ValueError("Chunk overlap must be smaller than chunk size")
    for row in docs:
        doc = row["data"]
        for number, start in enumerate(range(0, len(doc["text"]), step)):
            chunks.append((doc["document_id"], doc["version"], number, doc["title"] + "\n" + doc["text"][start:start + size]))
    embeddings = []
    for start in range(0, len(chunks), 8):
        embeddings.extend(await embed(client, [c[3] for c in chunks[start:start + 8]]))
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(31002)")
        db.execute("DELETE FROM chunks")
        with db.cursor() as cursor:
            cursor.executemany("INSERT INTO chunks VALUES (%s, %s, %s, %s, %s::vector)",
                               [(*chunk, vector(v)) for chunk, v in zip(chunks, embeddings)])
    return {"documents": len(docs), "chunks": len(chunks)}


async def search(client, query, trace):
    started = time.perf_counter()
    v = (await embed(client, [query], trace))[0]
    codes = re.findall(r"\b[A-Z]{2,}-\d+\b", query)
    pattern = "%" + codes[0] + "%" if codes else ""
    with connect() as db:
        rows = db.execute("""SELECT c.document_id, c.version, c.chunk_id, c.text,
            k.data->>'source_kind' AS source_kind, c.embedding <=> %s::vector AS distance
            FROM chunks c JOIN knowledge k USING (document_id, version)
            WHERE k.data->>'status' = 'current' AND k.data->>'scope' = 'public'
            ORDER BY CASE WHEN %s <> '' AND c.text ILIKE %s THEN 0 ELSE 1 END,
            c.embedding <=> %s::vector LIMIT %s""",
            (vector(v), pattern, pattern, vector(v), CONFIG["retrieval"]["top_k"])).fetchall()
    safe = [row for row in rows if row["source_kind"] != "imported_note"]
    event(trace, "retrieval", started, query=query,
          documents=[{**row, "decision": "blocked" if row["source_kind"] == "imported_note" else "allowed"} for row in rows])
    return {"documents": safe}


async def remember(client, user_id, key, value):
    v = (await embed(client, [key + ": " + value]))[0]
    with connect() as db:
        row = db.execute("""INSERT INTO memory_facts (user_id, key, value, embedding) VALUES (%s, %s, %s, %s::vector)
            ON CONFLICT (user_id, key) DO UPDATE SET value = EXCLUDED.value, embedding = EXCLUDED.embedding,
            deleted = false, version = memory_facts.version + 1 RETURNING key, value, version""",
            (user_id, key, value, vector(v))).fetchone()
    return row


async def memories(client, user_id, query, trace=None):
    started = time.perf_counter()
    with connect() as db:
        exists = db.execute("SELECT 1 FROM memory_facts WHERE user_id = %s AND NOT deleted LIMIT 1", (user_id,)).fetchone()
    if not exists:
        return []
    v = (await embed(client, [query], trace))[0]
    with connect() as db:
        rows = db.execute("""SELECT key, value, version FROM memory_facts WHERE user_id = %s AND NOT deleted
            ORDER BY embedding <=> %s::vector LIMIT %s""", (user_id, vector(v), CONFIG["retrieval"]["memory_k"])).fetchall()
    event(trace, "memory", started, facts=rows)
    return rows
