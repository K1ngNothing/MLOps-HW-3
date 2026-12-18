import argparse
import json
import os
import secrets
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", choices=["alice", "anton", "olga", "boris"], default="alice")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("env", "health", "seed", "index", "model-pull", "memory", "metrics"):
        sub.add_parser(name)
    for name in ("show", "trace", "confirm", "forget"):
        sub.add_parser(name).add_argument("id")
    chat = sub.add_parser("chat")
    chat.add_argument("dialog")
    chat.add_argument("text")
    remember = sub.add_parser("remember")
    remember.add_argument("key")
    remember.add_argument("value")
    args = parser.parse_args()
    if args.command == "env":
        path = Path(__file__).resolve().parents[1] / ".env"
        lines = path.read_text().splitlines() if path.exists() else []
        names = {line.split("=", 1)[0] for line in lines if "=" in line}
        values = {"POSTGRES_PASSWORD": secrets.token_hex(24), "AGENT_PORT": "8000", "DOMAIN_PORT": "8001",
                  "SERVICE_KEY": secrets.token_hex(24),
                  "USER_TOKENS": json.dumps({u: secrets.token_hex(24) for u in ("alice", "anton", "olga", "boris")}, separators=(",", ":"))}
        with path.open("a") as file:
            if lines:
                file.write("\n")
            for key, value in values.items():
                if key not in names:
                    file.write(key + "=" + value + "\n")
        path.chmod(0o600)
        print("Environment ready")
        return

    import asyncio  # noqa: I001
    import httpx
    from src.db import CONFIG, seed
    from src.retrieval import index

    if args.command == "seed":
        result = seed()
    elif args.command == "index":
        async def run():
            async with httpx.AsyncClient() as client:
                return await index(client)
        result = asyncio.run(run())
    elif args.command == "model-pull":
        for model in (CONFIG["model"]["name"], CONFIG["embedding"]["name"]):
            with httpx.stream("POST", os.environ["OLLAMA_URL"] + "/api/pull", timeout=1800, json={"name": model}) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    event = json.loads(line)
                    if "error" in event:
                        raise RuntimeError(event["error"])
            print("Ready: " + model)
        return
    else:
        token = json.loads(os.environ["USER_TOKENS"])[args.user]
        headers = {"Authorization": "Bearer " + token}
        method, body = "GET", None
        if args.command == "chat":
            with httpx.stream("POST", "http://agent:8000/dialogs/" + args.dialog, headers=headers,
                              json={"content": args.text}, timeout=180) as response:
                response.raise_for_status()
                event_name = ""
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event_name = line[7:]
                    elif line.startswith("data: "):
                        value = json.loads(line[6:])
                        if event_name == "text":
                            print(value["text"], end="", flush=True)
                        else:
                            print("\n" + event_name + ": " + json.dumps(value, ensure_ascii=False), flush=True)
            return
        if args.command == "show":
            path = "/dialogs/" + args.id
        elif args.command == "trace":
            path = "/requests/" + args.id
        elif args.command == "confirm":
            method, path = "POST", "/proposals/" + args.id + "/confirm"
        elif args.command == "remember":
            method, path, body = "PUT", "/memory/" + args.key, {"content": args.value}
        elif args.command == "forget":
            method, path = "DELETE", "/memory/" + args.id
        else:
            path = "/" + args.command
        response = httpx.request(method, "http://agent:8000" + path, headers=headers, json=body, timeout=180)
        response.raise_for_status()
        result = response.json()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
