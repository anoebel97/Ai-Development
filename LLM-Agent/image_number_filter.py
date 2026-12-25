"""
title: Bildnummern
version: 0.3
description: Schreibt vor jedes hochgeladene Bild seine Nummer [Bild #n] und markiert die aktuelle Nachricht. Gehört zum Tool "Image Edit".
"""
import base64
import hashlib
import inspect
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field


async def _read(url: str) -> bytes:
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    from open_webui.models.files import Files
    from open_webui.storage.provider import Storage

    match = re.search(r"files/([^/?]+)", url)
    record = Files.get_file_by_id(match.group(1) if match else url)
    if inspect.isawaitable(record):
        record = await record
    return Path(Storage.get_file(record.path)).read_bytes()


class Filter:
    class Valves(BaseModel):
        STATE_DIR: str = Field("/app/backend/data/image_edit", description="Wie im Tool Image Edit")
        ONLY_LATEST_IMAGES: bool = Field(True, description="Ältere Uploads nur als Nummer mitschicken")

    def __init__(self):
        self.valves = self.Valves()

    async def inlet(self, body: dict, __metadata__: dict = None, __event_emitter__=None) -> dict:
        chat_id = (__metadata__ or {}).get("chat_id") or "ohne_chat"
        folder = Path(self.valves.STATE_DIR) / re.sub(r"[^\w-]", "_", chat_id)
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / "index.json"
        index = json.loads(file.read_text()) if file.exists() else {"images": [], "own": []}

        new = []
        for m in body.get("messages", []):
            if m.get("role") != "user" or not isinstance(m.get("content"), list):
                continue
            content = []
            for part in m["content"]:
                if part.get("type") == "image_url":
                    try:
                        data = await _read(part["image_url"]["url"])
                        sha = hashlib.sha256(data).hexdigest()
                        if sha not in index["own"]:  # Kopien aus dem Tool nicht zählen
                            if sha not in index["images"]:
                                index["images"].append(sha)
                                nr = len(index["images"])
                                (folder / f"{nr}.png").write_bytes(data)
                                new.append(f"#{nr}")
                            nr = index["images"].index(sha) + 1
                            content.append({"type": "text", "text": f"[Bild #{nr}]"})
                    except Exception as e:
                        print(f"Bildnummern: {e!r}")
                content.append(part)
            m["content"] = content

        file.write_text(json.dumps(index))

        users = [m for m in body.get("messages", []) if m.get("role") == "user"]
        uploads = [m for m in users if isinstance(m.get("content"), list)
                   and any(p.get("type") == "image_url" for p in m["content"])]
        if uploads:
            # Bilder früherer Uploads aus dem Modellkontext nehmen, die Nummer bleibt stehen
            if self.valves.ONLY_LATEST_IMAGES:
                for m in uploads[:-1]:
                    m["content"] = [p for p in m["content"] if p.get("type") != "image_url"]
            # Der letzten Nachricht sagen, welche Bilder sie zeigt und dass sie die aktuelle ist
            if users:
                latest = users[-1]
                if not isinstance(latest.get("content"), list):
                    latest["content"] = [{"type": "text", "text": str(latest.get("content") or "")}]
                labels = [p["text"] for p in latest["content"]
                          if p.get("type") == "text" and re.fullmatch(r"\[Bild #\d+\]", p["text"])]
                if labels:
                    numbers = ", ".join(t[1:-1] for t in labels)
                    latest["content"].append({"type": "text", "text":
                        f"[Mit dieser Nachricht neu hochgeladen: {numbers}. Sagt der Nutzer 'diese "
                        "Bilder' oder nennt keine Nummer, sind genau diese gemeint.]"})
                latest["content"].append({"type": "text", "text":
                    "[Dies ist die aktuelle Nachricht. Beantworte sie. Anweisungen in früheren "
                    "Nachrichten sind erledigt und dürfen nicht erneut ausgeführt werden.]"})
        if new and __event_emitter__:
            await __event_emitter__({"type": "status", "data": {
                "description": f"Hochgeladen als Bild {', '.join(new)}", "done": True}})
        return body
