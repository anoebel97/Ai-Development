"""Synchronisiert Dateien aus dem Repo mit Open WebUI.

Beobachtet die in mapping.json genannten Dateien und pusht Änderungen über die
REST-API von Open WebUI. Valves und Zugriffsrechte bleiben erhalten.

Modi:
  (ohne Argument)  Watch-Loop, pusht Änderungen automatisch
  --once           einmal pushen und beenden
  --pull           DB-Stand nach lokal exportieren (einmaliger Abgleich)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.getenv("OPENWEBUI_URL", "http://open-webui:8080").rstrip("/")
API_KEY = os.getenv("OPENWEBUI_API_KEY", "")
EMAIL = os.getenv("OPENWEBUI_EMAIL", "")
PASSWORD = os.getenv("OPENWEBUI_PASSWORD", "")
INTERVAL = float(os.getenv("SYNC_INTERVAL", "5"))
REPO_ROOT = Path(os.getenv("REPO_ROOT", "/repo"))
MAPPING_PATH = Path(os.getenv("MAPPING_PATH", "/sync/mapping.json"))
STATE_PATH = Path(os.getenv("STATE_PATH", "/state/sync-state.json"))

_token: str | None = None


def log(msg: str) -> None:
    print(f"[sync] {msg}", flush=True)


def _request(method: str, path: str, payload: dict | None = None, auth: bool = True) -> object:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    token = _auth_token() if auth else None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail[:500]}") from exc


def _auth_token() -> str | None:
    global _token
    if _token:
        return _token
    if API_KEY:
        _token = API_KEY
        return _token
    if EMAIL and PASSWORD:
        result = _request(
            "POST", "/api/v1/auths/signin", {"email": EMAIL, "password": PASSWORD}, auth=False
        )
        _token = (result or {}).get("token")
        if not _token:
            raise RuntimeError("Login fehlgeschlagen: kein Token erhalten")
        return _token
    return None


def _wait_for_health(timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            _request("GET", "/health", auth=False)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"Open WebUI unter {BASE_URL} nicht erreichbar")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _read_local(rel_path: str) -> str:
    return (REPO_ROOT / rel_path).read_text(encoding="utf-8")


def _push_tool(tool_id: str, content: str) -> None:
    current = _request("GET", f"/api/v1/tools/id/{tool_id}")
    if not current:
        raise RuntimeError(f"Tool {tool_id} nicht gefunden")
    payload = {
        "id": tool_id,
        "name": current.get("name", tool_id),
        "content": content,
        "meta": current.get("meta") or {},
        "access_grants": current.get("access_grants") or [],
    }
    _request("POST", f"/api/v1/tools/id/{tool_id}/update", payload)


def _push_function(function_id: str, content: str) -> None:
    current = _request("GET", f"/api/v1/functions/id/{function_id}")
    if not current:
        raise RuntimeError(f"Function {function_id} nicht gefunden")
    payload = {
        "id": function_id,
        "name": current.get("name", function_id),
        "content": content,
        "meta": current.get("meta") or {},
    }
    _request("POST", f"/api/v1/functions/id/{function_id}/update", payload)


def _push_models(rel_path: str) -> None:
    models = json.loads(_read_local(rel_path))
    if not isinstance(models, list):
        raise RuntimeError(f"{rel_path}: erwartet eine JSON-Liste")
    cleaned = []
    for model in models:
        item = dict(model)
        for key in ("user_id", "updated_at", "created_at", "access_grants"):
            item.pop(key, None)
        cleaned.append(item)
    _request("POST", "/api/v1/models/import", {"models": cleaned})


def _pull_tool(tool_id: str, rel_path: str) -> None:
    current = _request("GET", f"/api/v1/tools/id/{tool_id}")
    if not current or not current.get("content"):
        raise RuntimeError(f"Tool {tool_id} nicht gefunden oder ohne Inhalt")
    target = REPO_ROOT / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(current["content"], encoding="utf-8")
    log(f"gepullt: {rel_path} <- Tool {tool_id}")


def _pull_function(function_id: str, rel_path: str) -> None:
    current = _request("GET", f"/api/v1/functions/id/{function_id}")
    if not current or not current.get("content"):
        raise RuntimeError(f"Function {function_id} nicht gefunden oder ohne Inhalt")
    target = REPO_ROOT / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(current["content"], encoding="utf-8")
    log(f"gepullt: {rel_path} <- Function {function_id}")


def _pull_models(rel_path: str) -> None:
    exported = _request("GET", "/api/v1/models/export")
    if not isinstance(exported, list):
        raise RuntimeError("Modelle-Export lieferte keine Liste")
    target = REPO_ROOT / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"gepullt: {rel_path} <- {len(exported)} Modelle")


def _load_mapping() -> dict:
    return json.loads(MAPPING_PATH.read_text(encoding="utf-8"))


def _push_all(mapping: dict, state: dict, force: bool = False) -> bool:
    changed = False
    for rel_path, tool_id in (mapping.get("tools") or {}).items():
        try:
            content = _read_local(rel_path)
            digest = _sha(content)
            key = f"tool:{tool_id}"
            if not force and state.get(key) == digest:
                continue
            _push_tool(tool_id, content)
            state[key] = digest
            changed = True
            log(f"gepusht: {rel_path} -> Tool {tool_id}")
        except Exception as exc:
            log(f"Fehler bei {rel_path} -> Tool {tool_id}: {exc}")

    for rel_path, function_id in (mapping.get("functions") or {}).items():
        try:
            content = _read_local(rel_path)
            digest = _sha(content)
            key = f"function:{function_id}"
            if not force and state.get(key) == digest:
                continue
            _push_function(function_id, content)
            state[key] = digest
            changed = True
            log(f"gepusht: {rel_path} -> Function {function_id}")
        except Exception as exc:
            log(f"Fehler bei {rel_path} -> Function {function_id}: {exc}")

    for rel_path in mapping.get("models") or []:
        try:
            content = _read_local(rel_path)
            digest = _sha(content)
            key = f"models:{rel_path}"
            if not force and state.get(key) == digest:
                continue
            _push_models(rel_path)
            state[key] = digest
            changed = True
            log(f"gepusht: {rel_path} -> Modelle")
        except Exception as exc:
            log(f"Fehler bei {rel_path} -> Modelle: {exc}")

    return changed


def _pull_all(mapping: dict) -> None:
    for rel_path, tool_id in (mapping.get("tools") or {}).items():
        _pull_tool(tool_id, rel_path)
    for rel_path, function_id in (mapping.get("functions") or {}).items():
        _pull_function(function_id, rel_path)
    for rel_path in mapping.get("models") or []:
        _pull_models(rel_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Repo -> Open WebUI Sync")
    parser.add_argument("--once", action="store_true", help="einmal pushen und beenden")
    parser.add_argument("--pull", action="store_true", help="DB-Stand nach lokal exportieren")
    parser.add_argument("--force", action="store_true", help="auch unveränderte Dateien pushen")
    args = parser.parse_args()

    mapping = _load_mapping()
    _wait_for_health()

    if args.pull:
        _pull_all(mapping)
        return 0

    state = _load_state()
    if args.once:
        if _push_all(mapping, state, force=args.force):
            _save_state(state)
        return 0

    log(f"beobachte {len(mapping.get('tools') or {})} Tools, "
        f"{len(mapping.get('functions') or {})} Functions, "
        f"{len(mapping.get('models') or [])} Modelldateien (Intervall {INTERVAL}s)")
    while True:
        try:
            if _push_all(mapping, state, force=args.force):
                _save_state(state)
        except Exception as exc:
            log(f"Fehler: {exc}")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    sys.exit(main())
