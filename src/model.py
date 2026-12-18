import asyncio
import json
import os
import time

import httpx

from src.db import CONFIG


def event(trace, stage, started, **values):
    if trace is not None:
        trace["events"].append({"stage": stage, "seconds": round(time.perf_counter() - started, 4), **values})


async def call(client, method, url, trace=None, **kwargs):
    for attempt in range(CONFIG["runtime"]["retries"] + 1):
        started = time.perf_counter()
        response = None
        state = "failed"
        try:
            response = await client.request(method, url, **kwargs)
            response.raise_for_status()
            result = response.json()
            state = "completed"
            return result
        except asyncio.CancelledError:
            state = "cancelled"
            raise
        except httpx.HTTPError as error:
            code = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            event(trace, "retry", started, attempt=attempt, status=code, error=type(error).__name__)
            if code is not None and code < 500 and code != 429:
                raise
            if attempt == CONFIG["runtime"]["retries"]:
                raise
        finally:
            event(trace, "http", started, method=method, url=url,
                  status=response.status_code if response is not None else None, state=state)
        await asyncio.sleep(0.2 * (attempt + 1))


async def embed(client, texts, trace=None):
    started = time.perf_counter()
    data = await call(client, "POST", os.environ["OLLAMA_URL"] + "/api/embed", trace,
                      json={"model": CONFIG["embedding"]["name"], "input": texts, "truncate": False,
                            "options": {"num_gpu": 0}}, timeout=60)
    vectors = data["embeddings"]
    if len(vectors) != len(texts) or any(len(v) != CONFIG["embedding"]["dimensions"] for v in vectors):
        raise ValueError("Invalid embeddings")
    event(trace, "embedding", started, count=len(texts), model=CONFIG["embedding"]["name"])
    return vectors


def payload(messages, tools=None, stream=False):
    data = {"model": CONFIG["model"]["name"], "messages": messages, "stream": stream,
            "think": False, "options": CONFIG["model"]["options"]}
    if tools:
        data["tools"] = tools
    if len(json.dumps(data, ensure_ascii=False)) > CONFIG["runtime"]["max_input_chars"]:
        raise RuntimeError("input_limit")
    return data


async def plan(client, messages, tools, trace):
    started = time.perf_counter()
    data = await call(client, "POST", os.environ["OLLAMA_URL"] + "/api/chat", trace,
                      json=payload(messages, tools), timeout=CONFIG["model"]["timeout_seconds"])
    event(trace, "llm_plan", started, input=messages.copy(), output=data["message"])
    return data["message"]


async def answer(client, messages, trace):
    data = payload(messages, stream=True)
    url = os.environ["OLLAMA_URL"] + "/api/chat"
    started = time.perf_counter()
    text = ""
    done = False
    response = None
    state = "failed"
    try:
        async with client.stream("POST", url, json=data, timeout=CONFIG["model"]["timeout_seconds"]) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise ValueError(data["error"])
                part = data.get("message", {}).get("content", "")
                if part:
                    text += part
                    yield part
                if data.get("done"):
                    if data.get("done_reason") == "length":
                        raise RuntimeError("output_limit")
                    done = True
            if not done or not text.strip():
                raise ValueError("Incomplete model response")
        state = "completed"
    except asyncio.CancelledError:
        state = "cancelled"
        raise
    finally:
        event(trace, "http", started, method="POST", url=url,
              status=response.status_code if response is not None else None, state=state)
        event(trace, "llm_answer", started, input=messages.copy(), output=text, complete=done)
