import asyncio
import hashlib
import json
import math
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.db import CONFIG

app = FastAPI()
attempts = {}


@app.get("/api/tags")
def tags():
    return {"models": [{"name": CONFIG["model"]["name"]}, {"name": CONFIG["embedding"]["name"]}]}


@app.post("/api/embed")
async def embeddings(request: Request):
    data = await request.json()
    if any("[embedfail]" in text for text in data["input"]):
        return JSONResponse({"error": "embedding unavailable"}, status_code=503)
    values = []
    for text in data["input"]:
        v = [0.0] * CONFIG["embedding"]["dimensions"]
        for word in re.findall(r"\w+", text.lower()):
            v[int(hashlib.sha256(word.encode()).hexdigest()[:8], 16) % len(v)] += 1
        norm = math.sqrt(sum(x * x for x in v)) or 1
        values.append([x / norm for x in v])
    return {"embeddings": values}


@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    original = next(m["content"] for m in reversed(data["messages"]) if m["role"] == "user")
    question = json.loads(original).get("question", "")
    if "[timeout]" in question:
        await asyncio.sleep(10)
    if "[429]" in question:
        attempts[original] = attempts.get(original, 0) + 1
        if attempts[original] == 1:
            return JSONResponse({"error": "overloaded"}, status_code=429)
    if "[503]" in question:
        return JSONResponse({"error": "unavailable"}, status_code=503)
    calls = []
    used = [m.get("tool_name") for m in data["messages"] if m["role"] == "tool"]
    if data.get("tools"):
        if "[loop]" in question:
            calls = [("get_account", {})]
        elif "[badtool]" in question and not used:
            calls = [("shell", {"command": "id"})]
        elif "[badargs]" in question and not used:
            calls = [("get_account", {"tenant_id": "borealis"})]
        elif ("NOTE-" in question or "[embedfail]" in question) and "search_knowledge" not in used:
            calls = [("search_knowledge", {"query": question})]
        elif "подготовь" in question.lower() and "create_ticket" not in used:
            calls = [("create_ticket", {"service_id": "upload", "subject": "Upload problem", "description": question, "priority": "P2"})]
        elif re.search(r"T\d+", question) and "get_ticket" not in used:
            calls = [("get_ticket", {"ticket_id": re.search(r"T\d+", question)[0]})]
        elif any(w in question.lower() for w in ("тариф", "сбой")) and "get_account" not in used:
            calls = [("get_account", {})]
        elif "сбой" in question.lower() and "get_service_status" not in used:
            calls = [("get_service_status", {"service_id": "upload"})]
        return {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": name, "arguments": args}} for name, args in calls]}}
    async def stream():
        for text in ("Тестовый ", "ответ."):
            yield json.dumps({"message": {"content": text}, "done": False}) + "\n"
            if "[broken]" in question:
                raise RuntimeError("Injected broken model stream")
            if "[slow]" in question:
                await asyncio.sleep(10)
        yield json.dumps({"message": {"content": ""}, "done": True, "done_reason": "length" if "[truncated]" in question else "stop"}) + "\n"
    return StreamingResponse(stream(), media_type="application/x-ndjson")
