"""
title: Image Edit
version: 0.3
description: Bilder im Chat ansehen, bearbeiten und kombinieren (ComfyUI).
"""
import asyncio
import base64
import hashlib
import inspect
import io
import json
import random
import re
import uuid
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field


# ---------- Bilder des Chats: 1.png, 2.png, ... in zeitlicher Reihenfolge ----------
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _add(folder: Path, index: dict, data: bytes) -> int:
    nr = len(index["images"]) + 1
    (folder / f"{nr}.png").write_bytes(data)
    index["images"].append(_sha(data))
    (folder / "index.json").write_text(json.dumps(index))
    return nr


async def _load_chat(state_dir: str, chat_id: str, messages):
    """Nimmt neue Uploads in die Nummerierung auf."""
    folder = Path(state_dir) / re.sub(r"[^\w-]", "_", chat_id or "ohne_chat")
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "index.json"
    index = json.loads(file.read_text()) if file.exists() else {"images": [], "own": []}
    for m in messages or []:
        if m.get("role") != "user" or not isinstance(m.get("content"), list):
            continue
        for part in m["content"]:
            if part.get("type") != "image_url":
                continue
            try:
                data = await _read(part["image_url"]["url"])
            except Exception:
                continue  # z. B. gelöschte Datei
            # "own" = Kopien, die dieses Tool dem Modell gezeigt hat
            if _sha(data) not in index["images"] + index["own"]:
                _add(folder, index, data)
    return folder, index


def _label(im: Image.Image, nr: int) -> Image.Image:
    draw = ImageDraw.Draw(im)
    size = max(20, im.width // 14)
    draw.rectangle([0, 0, size * 3, size + 12], fill="black")
    draw.text((8, 4), f"#{nr}", fill="yellow", font=ImageFont.load_default(size=size))
    return im


def _for_model(folder: Path, index: dict, image: Image.Image) -> str:
    """data:image-Rückgabe: Open WebUI gibt dem Modell das Bild zum Ansehen."""
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    index["own"].append(_sha(buf.getvalue()))
    (folder / "index.json").write_text(json.dumps(index))
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _open(folder: Path, nr: int, side: int) -> Image.Image:
    with Image.open(folder / f"{nr}.png") as im:
        im = im.convert("RGB")
    im.thumbnail((side, side))
    return _label(im, nr)


def _size(fmt: str):
    """None = wie das erste Eingabebild."""
    fmt = (fmt or "original").strip().lower()
    presets = {"original": None, "quer": (1344, 768), "hoch": (768, 1344), "quadrat": (1024, 1024)}
    if fmt in presets:
        return presets[fmt]
    match = re.fullmatch(r"(\d+)\s*x\s*(\d+)", fmt)
    if not match:
        raise ValueError(f"Unbekanntes Format '{fmt}'.")
    return tuple(max(256, min(int(x), 2048)) // 16 * 16 for x in match.groups())


class Tools:
    class Valves(BaseModel):
        COMFY_URL: str = Field("http://192.168.0.2:8188", description="ComfyUI auf PC 2")
        WORKFLOW_JSON: str = Field("", description="Inhalt der Workflow-Datei im API-Format")
        IMAGE_NODE_ID: str = Field("1", description="LoadImage-Node für das erste Bild")
        IMAGE2_NODE_ID: str = Field("11", description="LoadImage-Node für das zweite Bild")
        PROMPT_NODE_ID: str = Field("8", description="Node mit dem positiven Prompt")
        SEED_NODE_ID: str = Field("6", description="KSampler-Node")
        OUTPUT_NODE_ID: str = Field("2", description="Node, der das Ergebnisbild ausgibt")
        SIZE_NODE_ID: str = Field("5", description="Node mit width und height des Ergebnisses")
        MAX_RETRIES: int = Field(2, description="Zusätzliche Versuche pro Nachricht")
        STATE_DIR: str = Field("/app/backend/data/image_edit", description="Nummerierte Bilder je Chat")

    def __init__(self):
        self.valves = self.Valves()
        self._calls = {}

    async def peek_chat_images(self, number: int = 0, __messages__: list = None,
                               __chat_id__: str = None) -> str:
        """
        Lässt dich die Bilder dieses Chats ansehen (hochgeladene und erzeugte). Jedes trägt oben
        links seine Nummer (#1, #2, ...). Rufe das auf, wenn du nicht sicher weißt, welche Nummer
        der Nutzer meint.
        :param number: Nummer eines Bildes, oder 0 für eine Übersicht aller Bilder
        """
        try:
            folder, index = await _load_chat(self.valves.STATE_DIR, __chat_id__, __messages__)
            total = len(index["images"])
            if not total:
                return "In diesem Chat gibt es noch keine Bilder."
            if number:
                if not 1 <= number <= total:
                    return f"Bild #{number} gibt es nicht. Vorhanden: #1 bis #{total}."
                return _for_model(folder, index, _open(folder, number, 768))
            numbers = list(range(1, total + 1))[-12:]
            cols = min(4, len(numbers))
            sheet = Image.new("RGB", (cols * 384, -(-len(numbers) // cols) * 384), "gray")
            for i, nr in enumerate(numbers):
                sheet.paste(_open(folder, nr, 384), ((i % cols) * 384, (i // cols) * 384))
            return _for_model(folder, index, sheet)
        except Exception as e:
            return f"Fehler beim Ansehen: {e!r}"

    async def edit_image(self, number: int, prompt: str, format: str = "original", __messages__: list = None,
                         __chat_id__: str = None, __message_id__: str = None,
                         __event_emitter__=None) -> str:
        """
        Bearbeitet EIN Bild des Chats. Du bekommst das Ergebnis mit seiner neuen Nummer zu sehen.
        Erfüllt es den Wunsch nicht, rufe erneut auf: mit derselben Eingabenummer und einem
        konkreteren Prompt.
        :param number: Nummer des Eingabebildes (bei Zweifel zuerst peek_chat_images)
        :param prompt: Bearbeitungsanweisung auf Englisch
        :param format: Bildformat des Ergebnisses: "original" (wie das erste Eingabebild), "quer",
            "hoch", "quadrat" oder eine Größe wie "1920x1088". Nimm "quer", wenn mehrere Figuren
            nebeneinander Platz brauchen.
        """
        return await self._generate([number], prompt, format, __messages__, __chat_id__,
                                    __message_id__, __event_emitter__)

    async def combine_images(self, first: int, second: int, prompt: str, format: str = "original",
                             __messages__: list = None,
                             __chat_id__: str = None, __message_id__: str = None,
                             __event_emitter__=None) -> str:
        """
        Kombiniert ZWEI Bilder des Chats (hochgeladene oder erzeugte). Du bekommst das Ergebnis zu
        sehen. Erfüllt es den Wunsch nicht, rufe erneut mit denselben Nummern auf.
        :param first: Nummer von "image 1", bestimmt das Format des Ergebnisses
        :param second: Nummer von "image 2"
        :param prompt: Anweisung auf Englisch, verweist auf "image 1" und "image 2"
        :param format: Bildformat des Ergebnisses: "original" (wie das erste Eingabebild), "quer",
            "hoch", "quadrat" oder eine Größe wie "1920x1088". Nimm "quer", wenn mehrere Figuren
            nebeneinander Platz brauchen.
        """
        return await self._generate([first, second], prompt, format, __messages__, __chat_id__,
                                    __message_id__, __event_emitter__)

    async def _generate(self, numbers, prompt, fmt, messages, chat_id, message_id, emitter):
        try:
            v = self.valves
            key = message_id or chat_id
            if self._calls.get(key, 0) > v.MAX_RETRIES:
                return "Versuchslimit erreicht. Kein weiterer Aufruf. Nenne kurz, was noch fehlt."
            folder, index = await _load_chat(v.STATE_DIR, chat_id, messages)
            total = len(index["images"])
            if any(not 1 <= n <= total for n in numbers):
                return f"Ungültige Nummer. Vorhanden: {total} Bilder. Sieh sie mit peek_chat_images an."
            self._calls[key] = self._calls.get(key, 0) + 1

            if not v.WORKFLOW_JSON.strip():
                return "Fehler: Die Valve WORKFLOW_JSON ist leer."
            wf = json.loads(v.WORKFLOW_JSON)
            image_nodes = [v.IMAGE_NODE_ID, v.IMAGE2_NODE_ID][:len(numbers)]
            for node in (*image_nodes, v.PROMPT_NODE_ID, v.SEED_NODE_ID, v.OUTPUT_NODE_ID):
                if node not in wf:
                    return f"Fehler: Node '{node}' fehlt im Workflow. Bitte die Valves prüfen."
            if len(numbers) == 1:
                wf.pop(v.IMAGE2_NODE_ID, None)
                for n in wf.values():
                    n["inputs"] = {k: x for k, x in n["inputs"].items()
                                   if not (isinstance(x, list) and x[0] == v.IMAGE2_NODE_ID)}
            size = _size(fmt)
            if size:
                if v.SIZE_NODE_ID not in wf:
                    return f"Fehler: Node '{v.SIZE_NODE_ID}' fehlt im Workflow. Bitte die Valves prüfen."
                wf[v.SIZE_NODE_ID]["inputs"].update(width=size[0], height=size[1])
            wf[v.PROMPT_NODE_ID]["inputs"]["prompt"] = prompt
            wf[v.SEED_NODE_ID]["inputs"]["seed"] = random.randrange(2**50)

            async with httpx.AsyncClient(base_url=v.COMFY_URL.rstrip("/"), timeout=60) as client:
                for node, nr in zip(image_nodes, numbers):
                    r = await client.post("/upload/image", files={
                        "image": (f"{uuid.uuid4().hex}.png", (folder / f"{nr}.png").read_bytes())})
                    r.raise_for_status()
                    wf[node]["inputs"]["image"] = r.json()["name"]

                r = await client.post("/prompt", json={"prompt": wf})
                if r.status_code != 200:
                    return f"ComfyUI lehnt den Workflow ab: {r.text[:500]}"
                prompt_id = r.json()["prompt_id"]
                for _ in range(300):  # bis ca. 10 Minuten
                    await asyncio.sleep(2)
                    history = (await client.get(f"/history/{prompt_id}")).json()
                    if prompt_id in history:
                        break
                else:
                    return "Fehler: Zeitüberschreitung bei ComfyUI."
                output = history[prompt_id].get("outputs", {}).get(v.OUTPUT_NODE_ID)
                if not output:
                    return f"ComfyUI-Fehler: {str(history[prompt_id].get('status'))[:500]}"
                r = await client.get("/view", params=output["images"][0])
                r.raise_for_status()

            nr = _add(folder, index, r.content)
            url = "data:image/png;base64," + base64.b64encode(r.content).decode()
            await emitter({"type": "files", "data": {"files": [{"type": "image", "url": url}]}})
            await emitter({"type": "status", "data": {"description": f"Bild #{nr} erstellt", "done": True}})
            return _for_model(folder, index, _open(folder, nr, 768))
        except Exception as e:
            return f"Fehler bei der Bildbearbeitung: {e!r}"
