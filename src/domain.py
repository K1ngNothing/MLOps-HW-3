import os
import secrets
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field

from src.db import connect, current_user, database_health, lifespan

app = FastAPI(title="NimbusDesk domain API", lifespan=lifespan)


def state():
    with connect() as db:
        row = db.execute("SELECT data FROM domain.state WHERE name = 'initial'").fetchone()
    if row is None:
        raise HTTPException(503, "Run make seed first")
    return row["data"]


@app.get("/health")
def health():
    return database_health()


@app.get("/account")
def account(user: dict = Depends(current_user)):
    return next(a for a in state()["accounts"] if a["tenant_id"] == user["tenant_id"])


@app.get("/services/{service_id}")
def service_status(service_id: str, user: dict = Depends(current_user)):
    region = account(user)["region"]
    status = next((s for s in state()["service_statuses"] if s["service_id"] == service_id and s["region"] == region), None)
    if status is None:
        raise HTTPException(404, "Unknown service")
    return status


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str, user: dict = Depends(current_user)):
    with connect() as db:
        row = db.execute("SELECT data FROM domain.requests WHERE ticket_id = %s AND data->>'user_id' = %s",
                         (ticket_id, user["user_id"])).fetchone()
    if row is None:
        raise HTTPException(404, "Ticket not found")
    return row["data"]


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=3000)
    priority: Literal["P1", "P2", "P3"] = "P3"


async def lost_response():
    yield b""
    raise RuntimeError("Injected lost write response")


@app.post("/tickets")
def create_ticket(body: Ticket, user: dict = Depends(current_user),
                  idempotency_key: str = Header(min_length=1, max_length=200),
                  x_service_key: str = Header(default=""), x_fault: str = Header(default="")):
    if not secrets.compare_digest(x_service_key, os.environ["SERVICE_KEY"]):
        raise HTTPException(403, "Invalid service key")
    ticket = {**body.model_dump(), "ticket_id": "T-" + uuid4().hex, "status": "open",
              "user_id": user["user_id"], "tenant_id": user["tenant_id"]}
    fail = False
    with connect() as db:
        row = db.execute("""INSERT INTO domain.requests (ticket_id, data, idempotency_key) VALUES (%s, %s, %s)
            ON CONFLICT DO NOTHING RETURNING data, faulted""", (ticket["ticket_id"], Jsonb(ticket), idempotency_key)).fetchone()
        if row is None:
            row = db.execute("SELECT data, faulted FROM domain.requests WHERE data->>'user_id' = %s AND idempotency_key = %s",
                             (user["user_id"], idempotency_key)).fetchone()
        if any(row["data"][key] != value for key, value in body.model_dump().items()):
            raise HTTPException(409, "Idempotency key content mismatch")
        if os.environ.get("TEST_MODE") == "1" and x_fault == "lost_write_response_once":
            fail = db.execute("UPDATE domain.requests SET faulted = true WHERE ticket_id = %s AND NOT faulted RETURNING ticket_id",
                              (row["data"]["ticket_id"],)).fetchone() is not None
    if fail:
        return StreamingResponse(lost_response(), media_type="application/json")
    return row["data"]
