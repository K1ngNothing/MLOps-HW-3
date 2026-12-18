import json
import os
import secrets
import tomllib
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Header, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / "config.toml").read_text())
for variable, section, key in [("REQUEST_TIMEOUT", "runtime", "timeout_seconds"), ("MODEL_TIMEOUT", "model", "timeout_seconds")]:
    if variable in os.environ:
        CONFIG[section][key] = float(os.environ[variable])
VERSION = CONFIG["app"]["version"]


def connect(autocommit=False):
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=5, autocommit=autocommit)


@asynccontextmanager
async def lifespan(app):
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(31001)")
        db.execute((ROOT / "src/schema.sql").read_text())
    yield


def seed():
    state = json.loads((ROOT / "data/service_state.json").read_text())
    tickets = state.pop("tickets")
    with connect() as db:
        db.execute("INSERT INTO domain.state VALUES ('initial', %s) ON CONFLICT DO NOTHING", (Jsonb(state),))
        for ticket in tickets:
            db.execute("INSERT INTO domain.requests (ticket_id, data) VALUES (%s, %s) ON CONFLICT DO NOTHING", (ticket["ticket_id"], Jsonb(ticket)))
        for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines():
            if line.strip():
                doc = json.loads(line)
                db.execute("INSERT INTO knowledge VALUES (%s, %s, %s) ON CONFLICT (document_id, version) DO UPDATE SET data = EXCLUDED.data", (doc["document_id"], doc["version"], Jsonb(doc)))
        db.execute("INSERT INTO agent_dialogs SELECT 'alice', dialog_id, messages FROM conversations ON CONFLICT DO NOTHING")
    return {"seed": "ok"}


def database_health():
    with connect() as db:
        distance = db.execute("SELECT '[1,0]'::vector <-> '[0,1]'::vector AS distance").fetchone()["distance"]
        count = db.execute("SELECT count(*) AS count FROM chunks").fetchone()["count"]
    return {"postgres": "ok", "pgvector": "ok", "vector_distance": distance, "chunks": count, "version": VERSION}


def current_user(authorization: str = Header(default="")):
    tokens = json.loads(os.environ["USER_TOKENS"])
    token = authorization.removeprefix("Bearer ")
    owner = next((name for name, value in tokens.items() if secrets.compare_digest(value, token)), None)
    if owner is None or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Invalid bearer token")
    with connect() as db:
        row = db.execute("SELECT data FROM domain.state WHERE name = 'initial'").fetchone()
    if row is None:
        raise HTTPException(503, "Run make seed first")
    user = next((u for u in row["data"]["identities"] if u["user_id"] == owner), None)
    if user is None:
        raise HTTPException(401, "Unknown identity")
    return user


def redact(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    secrets_to_remove = list(json.loads(os.environ.get("USER_TOKENS", "{}")).values())
    secrets_to_remove += [os.environ.get("SERVICE_KEY", ""), os.environ.get("POSTGRES_PASSWORD", "")]
    for secret in secrets_to_remove:
        if secret:
            text = text.replace(secret, "[redacted]")
    return json.loads(text)


def save_request(request_id, state, trace):
    requests = [event for event in trace["events"] if event["stage"] == "http"]
    errors = sum(event["state"] == "failed" or (event["state"] == "cancelled" and state == "timed_out") for event in requests)
    trace["metrics"] = {"requests": len(requests), "errors": errors,
                        "error_rate": errors / len(requests) if requests else 0.0}
    with connect() as db:
        db.execute("UPDATE agent_requests SET state = %s, trace = %s WHERE request_id = %s", (state, Jsonb(redact(trace)), request_id))
