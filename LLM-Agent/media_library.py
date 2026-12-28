"""
title: Media Library
author: media-tagger
version: 1.3
description: Sucht in der Bildbibliothek (Pfade + WD14-Tags + SigLIP2-Embeddings). Das Modell entscheidet selbst, was es sucht, zeigt und ansieht.
requirements: pillow, numpy, onnxruntime, tokenizers, huggingface_hub
"""
import asyncio
import base64
import io
import json
import os
import random
import re
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field


@lru_cache(maxsize=64)
def _font(px: int):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


@lru_cache(maxsize=512)
def _render(abs_path: str, mtime: float, size: int) -> str:
    with Image.open(abs_path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class Tools:
    class Valves(BaseModel):
        DB_PATH: str = Field("/library/library.db", description="Pfad zur library.db im Container")
        MEDIA_ROOT: str = Field("/media", description="Wurzelordner der Bilder im Container")
        DEFAULT_SIZE: int = Field(512, description="Bildgröße (längste Kante, px), wenn das Modell keine angibt")
        MAX_SIZE: int = Field(2048, description="Größte erlaubte Bildgröße (px)")
        VIEW_SIZE: int = Field(640, description="Größe, in der sich das Modell ein einzelnes Bild ansieht (px)")
        MAX_SHOW: int = Field(30, description="Höchstzahl Bilder pro Anzeige im Chat")
        MAX_LIST: int = Field(60, description="Höchstzahl Treffer pro Suche")
        TAGS_IN_RESULT: int = Field(30, description="Tags pro Treffer, die das Modell zu sehen bekommt")
        EMBED_REPO: str = Field("onnx-community/siglip2-base-patch16-224-ONNX",
                                description="HF-Repo mit dem SigLIP2-Textmodell (muss zum Bildmodell des Taggers passen)")
        EMBED_TEXT_FILE: str = Field("onnx/text_model_quantized.onnx", description="Textmodell-Datei im Repo")
        EMBED_VISION_FILE: str = Field("onnx/vision_model_quantized.onnx",
                                       description="Vision-Modell-Datei im Repo (muss zum Tagger passen)")
        EMBED_TOKENIZER_FILE: str = Field("tokenizer.json", description="Tokenizer-Datei im Repo")
        CHAT_STATE_DIR: str = Field("/app/backend/data/image_edit",
                                    description="Ordner mit den nummerierten Chat-Bildern (wie im Tool Image Edit)")

    def __init__(self):
        self.valves = self.Valves()
        self.citation = False
        self._vocab_cache = None
        self._emb_model = None
        self._emb_cache = None
        self._vision_model = None

    # ---------- Helfer ----------
    def _db(self) -> sqlite3.Connection:
        path = self.valves.DB_PATH
        if not Path(path).is_file():
            raise RuntimeError(f"Datenbank nicht gefunden: {path}. Ordner mit library.db nicht gemountet?")
        try:
            con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
            con.row_factory = sqlite3.Row
            con.execute("SELECT 1 FROM images LIMIT 1")
            return con
        except sqlite3.Error as e:
            raise RuntimeError(f"SQLite-Fehler beim Öffnen von {path}: {e}") from e

    def _abs(self, rel: str) -> Path:
        root = Path(self.valves.MEDIA_ROOT).resolve()
        p = (root / rel).resolve()
        if not p.is_relative_to(root) or not p.is_file():
            raise ValueError(f"Bild nicht gefunden: {rel}")
        return p

    @staticmethod
    def _toks(text: str):
        return re.findall(r"[^\W_]+", (text or "").lower())

    @staticmethod
    def _list(value) -> List[str]:
        """Akzeptiert Liste, JSON-Liste als Text oder einen einzelnen Text."""
        if isinstance(value, (list, tuple)):
            items = [str(x) for x in value]
        else:
            s = str(value or "").strip()
            items = []
            if s.startswith("["):
                try:
                    v = json.loads(s)
                    if isinstance(v, list):
                        items = [str(x) for x in v]
                except Exception:
                    pass
            if not items and s:
                items = [s] if "\n" not in s else s.splitlines()
        return [t.strip().strip("\"' ").strip() for t in items if t.strip().strip("\"' ").strip()]

    def _px(self, size_px) -> int:
        try:
            n = int(re.sub(r"\D", "", str(size_px))) if size_px else 0
        except Exception:
            n = 0
        return max(64, min(n or self.valves.DEFAULT_SIZE, self.valves.MAX_SIZE))

    def _norm(self, t: str) -> str:
        root = str(Path(self.valves.MEDIA_ROOT).resolve()).replace("\\", "/").rstrip("/") + "/"
        t = str(t).replace("\\", "/").strip()
        if t.startswith(root):
            t = t[len(root):]
        return t.lstrip("/")

    def _fuzzy(self, con, t: str):
        """Gekürzten/ungenauen Namen einem Pfad zuordnen -> (pfad | None, [kandidaten])."""
        q = t.replace("…", "").replace("...", "").strip().strip("\"'").strip()
        if not q:
            return None, []
        esc = _like_escape(q)
        for pat in (esc + "%", "%/" + esc + "%", "%" + esc + "%"):
            rows = [r[0] for r in con.execute("SELECT path FROM images WHERE path LIKE ? ESCAPE '\\' LIMIT 6", (pat,))]
            if len(rows) == 1:
                return rows[0], []
            if len(rows) > 1:
                return None, rows[:5]
        return None, []

    def _resolve(self, paths):
        """Pfade prüfen. Gekürzte Namen werden zugeordnet, wenn sie eindeutig sind."""
        out, bad, notes, con = [], [], [], None
        try:
            for t in self._list(paths):
                n = self._norm(t)
                try:
                    self._abs(n)
                    if n not in out:
                        out.append(n)
                    continue
                except ValueError:
                    pass
                if con is None:
                    con = self._db()
                found, cands = self._fuzzy(con, n)
                if found:
                    try:
                        self._abs(found)
                        if found not in out:
                            out.append(found)
                        notes.append(f"'{t}' -> {found}")
                        continue
                    except ValueError:
                        pass
                bad.append(f"{t} (mehrdeutig, Kandidaten: {', '.join(cands)})" if cands else t)
        finally:
            if con is not None:
                con.close()
        return out, bad, notes

    @staticmethod
    def _wm(words, w: str) -> bool:
        # ab 4 Buchstaben Wortanfang, kürzere Wörter (z. B. Namen wie "Mia") nur exakt
        return any(x.startswith(w) for x in words) if len(w) >= 4 else w in words

    def _fts(self, words, op: str) -> str:
        return f" {op} ".join(f'"{w}"' + ("*" if len(w) >= 4 else "") for w in words)

    def _analyze(self, row, words):
        tags = [t.strip() for t in (row["tags"] or "").split(",") if t.strip()]
        chars = [c.strip() for c in (row["characters"] or "").split(",") if c.strip()]
        path_w = set(self._toks(row["path"]))
        tag_ws = [(t, set(self._toks(t))) for t in tags + chars]
        hit = [self._wm(path_w, w) or any(self._wm(ws, w) for _, ws in tag_ws) for w in words]
        matching, multi = [], 0
        for t, ws in tag_ws:
            g = sum(1 for w in words if self._wm(ws, w))
            if g:
                matching.append(t)
                multi += g >= 2
        return hit, matching, multi, [t for t in tags if t not in matching]

    def _search_topic(self, con, topic: str):
        words = list(dict.fromkeys(self._toks(topic)))
        if not words:
            return words, []
        sql = ("SELECT path, tags, characters FROM images_fts WHERE images_fts MATCH ? "
               "ORDER BY bm25(images_fts, 5.0, 1.0, 3.0) LIMIT 500")
        rows = list(con.execute(sql, (self._fts(words, "AND"),)).fetchall())
        if len(words) > 1:
            seen = {r["path"] for r in rows}
            rows += [r for r in con.execute(sql, (self._fts(words, "OR"),)).fetchall() if r["path"] not in seen]
        scored = []
        for idx, r in enumerate(rows):
            hit, matching, multi, others = self._analyze(r, words)
            scored.append((-(sum(hit) * 10 + multi * 3), idx, r, hit, matching, others))
        scored.sort(key=lambda x: (x[0], x[1]))
        return words, scored

    # ---------- Embeddings (SigLIP2) ----------
    def _emb(self):
        """Lädt Tokenizer + Textmodell einmalig (lazy)."""
        if self._emb_model is not None:
            return self._emb_model
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            from huggingface_hub import hf_hub_download
        except Exception as e:
            raise RuntimeError(f"Embedding-Abhängigkeiten fehlen: {e}") from e
        repo = self.valves.EMBED_REPO
        tok_path = hf_hub_download(repo, self.valves.EMBED_TOKENIZER_FILE)
        mdl_path = hf_hub_download(repo, self.valves.EMBED_TEXT_FILE)
        tok = Tokenizer.from_file(tok_path)
        try:
            tok.enable_truncation(max_length=64)
            tok.enable_padding(length=64, pad_id=0)
        except AttributeError:
            pass
        sess = ort.InferenceSession(mdl_path, providers=ort.get_available_providers())
        self._emb_model = (tok, sess)
        return self._emb_model

    def _text_emb(self, texts):
        import numpy as np
        tok, sess = self._emb()
        enc = tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        v = sess.run(None, {"input_ids": ids})[1]
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)

    def _vision(self):
        """Lädt das SigLIP2-Vision-Modell einmalig (lazy)."""
        if self._vision_model is not None:
            return self._vision_model
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
        except Exception as e:
            raise RuntimeError(f"Embedding-Abhängigkeiten fehlen: {e}") from e
        mdl_path = hf_hub_download(self.valves.EMBED_REPO, self.valves.EMBED_VISION_FILE)
        sess = ort.InferenceSession(mdl_path, providers=ort.get_available_providers())
        self._vision_model = (sess, sess.get_inputs()[0].name)
        return self._vision_model

    def _image_emb(self, path: Path):
        """Bild-Embedding wie im Tagger (RGB, 224x224, (x-0.5)/0.5, NCHW, L2-normalisiert)."""
        import numpy as np
        sess, inp = self._vision()
        with Image.open(path) as im:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, "WHITE")
            bg.alpha_composite(im)
            im = bg.convert("RGB").resize((224, 224), Image.BILINEAR)
        x = np.asarray(im, dtype=np.float32) / 255.0
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]
        v = sess.run(None, {inp: x})[1][0].astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    def _image_embeddings(self, con):
        """(Pfade, Matrix) aller Bilder mit Embedding; gecacht bis sich die DB ändert."""
        import numpy as np
        cols = {r[1] for r in con.execute("PRAGMA table_info(images)")}
        if "embedding" not in cols:
            return [], None
        meta = con.execute("SELECT COUNT(*), MAX(mtime), SUM(LENGTH(embedding)) "
                           "FROM images WHERE embedding IS NOT NULL").fetchone()
        key = (meta[0], meta[1], meta[2])
        if self._emb_cache and self._emb_cache[0] == key:
            return self._emb_cache[1]
        rows = con.execute("SELECT path, embedding FROM images WHERE embedding IS NOT NULL").fetchall()
        paths = [r[0] for r in rows]
        V = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else None
        self._emb_cache = (key, (paths, V))
        return paths, V

    def _semantic(self, con, query: str, limit: int):
        import numpy as np
        paths, V = self._image_embeddings(con)
        if V is None:
            return [], 0
        q = self._text_emb([query])[0]
        sc = V @ q
        order = np.argsort(-sc)[:limit]
        return [(paths[i], float(sc[i])) for i in order], len(paths)

    def _similar(self, con, q, limit: int, skip: str = ""):
        import numpy as np
        paths, V = self._image_embeddings(con)
        if V is None:
            return [], 0
        sc = V @ q
        order = np.argsort(-sc)
        out = []
        for i in order:
            if paths[i] == skip:
                continue
            out.append((paths[i], float(sc[i])))
            if len(out) >= limit:
                break
        return out, len(paths)

    def _chat_image(self, chat_id: str, number: int) -> Path:
        """Bild aus dem Chat-Ordner von Image Edit (1.png, 2.png, ...)."""
        folder = Path(self.valves.CHAT_STATE_DIR) / re.sub(r"[^\w-]", "_", chat_id or "ohne_chat")
        p = folder / f"{int(number)}.png"
        if not p.is_file():
            raise ValueError(f"Chat-Bild #{number} nicht gefunden.")
        return p

    async def _display(self, paths, px: int, emitter):
        """Alle Bilder in EINEM Event an den Chat schicken."""
        paths = paths[: self.valves.MAX_SHOW]

        def build():
            out = []
            for rel in paths:
                p = self._abs(rel)
                out.append(_render(str(p), p.stat().st_mtime, px))
            return out

        uris = await asyncio.to_thread(build)
        if not emitter:
            raise RuntimeError("Kein Event-Emitter vorhanden")
        await emitter({"type": "files", "data": {"files": [{"type": "image", "url": u} for u in uris]}})
        await emitter({"type": "status", "data": {"description": f"{len(uris)} Bild(er) angezeigt ({px}px)", "done": True}})
        return paths

    # ---------- Tools ----------
    async def search_images(self, topics: List[str], count: int, offset: int = 0,
                            exclude: Optional[List[str]] = None) -> str:
        """
        Sucht Bilder in der Bibliothek und listet die Treffer auf. Zeigt dem Nutzer NICHTS an
        (dafür gibt es show_images). Durchsucht Ordner- und Dateinamen (z. B. "Sommer/2025.jpg")
        und die automatischen englischen Tags: Ein Suchwort gilt als gefunden, wenn es im Pfad
        ODER in einem Tag steht. Die Treffer sind nach Übereinstimmung sortiert; pro Treffer siehst
        du, welche Wörter gefunden wurden (✓) oder fehlen (✗), und die Tags. Du schreibst die
        Suchwörter selbst (englisch für Tags, Originalwörter für Ordner/Dateinamen, Synonyme
        möglich). Die Tags stammen von einem automatischen Anime-Tagger: Sie sind eine Schätzung und
        können Details auslassen oder falsch sein. Die tatsächlichen Bilder siehst du nur mit
        peek_images. Wichtig: Die Pfade sind keine Bild-URLs. Markdown-Bilder oder <img>-Tags mit
        diesen Pfaden werden in Open WebUI nicht korrekt dargestellt.
        Für Eigenschaften, die der Tagger nicht als Tag kennt (z. B. "slim", "chubby", "muscular",
        Stimmung, Bildaufbau), nutze stattdessen search_semantic.
        :param topics: Liste von Suchanfragen, eine pro Person/Motiv/Anlass, z. B. ["summer Sommer 2025"]
            oder ["Sasha", "Lena", "Mira"]. Mehrere Themen werden gleichmäßig auf count verteilt.
        :param count: Wie viele Treffer insgesamt zurückgegeben werden
        :param offset: Überspringt pro Thema die ersten N Treffer (zum Weiterblättern)
        :param exclude: Pfade, die nicht erneut vorkommen sollen (z. B. schon gezeigte Bilder)
        """
        topic_list = self._list(topics)[:6]
        if not topic_list:
            return "Keine Suchanfrage übergeben."
        count = max(1, min(int(count), self.valves.MAX_LIST))
        offset = max(0, int(offset or 0))
        excl = {self._norm(x) for x in self._list(exclude)}
        con = self._db()
        try:
            per = [self._search_topic(con, t) for t in topic_list]
        finally:
            con.close()

        heads, lists = [], []
        for ti, (t, (words, scored)) in enumerate(zip(topic_list, per), 1):
            if not scored:
                heads.append(f"Thema {ti} '{t}': keine Kandidaten.")
                lists.append([])
                continue
            n_full = sum(1 for x in scored if all(x[3]))
            dead = [w for i, w in enumerate(words) if not any(x[3][i] for x in scored)]
            items = [x for x in scored if x[2]["path"] not in excl][offset:]
            h = f"Thema {ti} '{t}': {len(scored)} Kandidaten, {n_full} mit allen Wörtern"
            if dead:
                h += f"; ohne Treffer: {', '.join(dead)}"
            heads.append(h + ".")
            lists.append([(ti, words, x) for x in items])

        chosen, used, pos = [], set(), [0] * len(lists)
        while len(chosen) < count and any(pos[i] < len(lists[i]) for i in range(len(lists))):
            for i, lst in enumerate(lists):
                while pos[i] < len(lst) and lst[pos[i]][2][2]["path"] in used:
                    pos[i] += 1
                if pos[i] < len(lst) and len(chosen) < count:
                    chosen.append(lst[pos[i]])
                    used.add(lst[pos[i]][2][2]["path"])
                    pos[i] += 1
        if not chosen:
            return "\n".join(heads) + "\nKeine (weiteren) Treffer."
        chosen.sort(key=lambda c: (c[0], c[2][1]))  # nach Thema gruppiert

        lines = []
        for ti, words, x in chosen:
            r, hit, matching, others = x[2], x[3], x[4], x[5]
            flags = " ".join(f"{w}{'✓' if h else '✗'}" for w, h in zip(words, hit))
            rest = others[: max(0, self.valves.TAGS_IN_RESULT - len(matching))]
            topic = f" [Thema {ti}]" if len(topic_list) > 1 else ""
            lines.append(f"- {r['path']}{topic} | Wörter: {flags} | passende Tags: {', '.join(matching) or '-'} | "
                         f"weitere Tags: {', '.join(rest) or '-'}")
        return "\n".join(heads) + "\n" + "\n".join(lines)

    async def search_semantic(self, query: str, count: int = 20, offset: int = 0,
                              exclude: Optional[List[str]] = None) -> str:
        """
        Semantische Bildsuche über SigLIP2-Embeddings. Findet Bilder nach Bedeutung statt nach
        exakten Tags — gut für Eigenschaften, die der Tag-Tagger nicht kennt (z. B. "slim",
        "chubby", "muscular", "outdoor", "close-up", "dark mood"). Die Anfrage ist ein kurzer
        englischer Satz oder eine Beschreibung, z. B. "a slim woman in a red dress". Die Treffer
        sind nach Ähnlichkeit sortiert (höher = besser). Zeigt dem Nutzer NICHTS an (dafür
        show_images). Die Tags der Treffer werden mitgeliefert, damit du sie prüfen kannst.
        :param query: Beschreibung dessen, was gesucht wird (englisch, ein Satz)
        :param count: Wie viele Treffer zurückgegeben werden
        :param offset: Überspringt die ersten N Treffer (zum Weiterblättern)
        :param exclude: Pfade, die nicht erneut vorkommen sollen
        """
        q = (query or "").strip()
        if not q:
            return "Keine Suchanfrage übergeben."
        count = max(1, min(int(count or 20), self.valves.MAX_LIST))
        offset = max(0, int(offset or 0))
        excl = {self._norm(x) for x in self._list(exclude)}
        con = self._db()
        try:
            hits, total = self._semantic(con, q, count + offset + len(excl) + 50)
            if not hits:
                return ("Keine Embeddings in der Datenbank. Der Tagger muss mit EMBED=1 laufen "
                        "und die Spalte embedding füllen.")
            hits = [h for h in hits if h[0] not in excl][offset: offset + count]
            if not hits:
                return f"Keine (weiteren) Treffer für '{q}'."
            paths = [h[0] for h in hits]
            marks = ",".join("?" * len(paths))
            tags = {r[0]: (r[1] or "") for r in con.execute(
                f"SELECT path, tags FROM images WHERE path IN ({marks})", paths)}
        finally:
            con.close()
        lines = [f"Semantische Suche '{q}': {len(hits)} Treffer (von {total} Bildern mit Embedding)."]
        for p, s in hits:
            t = [x.strip() for x in tags.get(p, "").split(",") if x.strip()]
            lines.append(f"- {p} | Ähnlichkeit: {s:.3f} | Tags: {', '.join(t[:self.valves.TAGS_IN_RESULT]) or '-'}")
        return "\n".join(lines)

    async def search_similar(self, paths: Optional[List[str]] = None, chat_image: int = 0,
                             count: int = 20, offset: int = 0,
                             exclude: Optional[List[str]] = None,
                             __chat_id__: str = None) -> str:
        """
        Findet Bilder in der Bibliothek, die einem Vergleichsbild ähnlich sehen (Bild→Bild über
        SigLIP2-Embeddings). Gut für "mehr wie dieses", gleiche Person/Motiv/Stimmung, Varianten
        oder ähnliche Posen. Das Vergleichsbild kommt entweder aus der Bibliothek (paths) oder
        aus dem Chat (chat_image = Nummer aus peek_chat_images). Zeigt dem Nutzer NICHTS an
        (dafür show_images). Die Ähnlichkeitswerte sind nur eine relative Reihenfolge, keine
        absolute Schwelle — prüfe die Treffer mit peek_images.
        :param paths: Bibliothekspfade als Vergleichsbild (einer oder mehrere; gekürzte Namen werden zugeordnet)
        :param chat_image: Nummer eines Chat-Bildes als Vergleichsbild (0 = keins)
        :param count: Wie viele Treffer zurückgegeben werden
        :param offset: Überspringt die ersten N Treffer (zum Weiterblättern)
        :param exclude: Pfade, die nicht erneut vorkommen sollen
        """
        count = max(1, min(int(count or 20), self.valves.MAX_LIST))
        offset = max(0, int(offset or 0))
        excl = {self._norm(x) for x in self._list(exclude)}
        ok, bad, notes = self._resolve(paths or [])
        if not ok and not chat_image:
            return f"Kein Vergleichsbild. Nicht gefunden: {'; '.join(bad) or '-'}"
        try:
            if chat_image:
                src = self._chat_image(__chat_id__, chat_image)
                label = f"Chat-Bild #{chat_image}"
                skip = ""
            else:
                src = self._abs(ok[0])
                label = ok[0]
                skip = ok[0]
            q = self._image_emb(src)
        except Exception as e:
            return f"Vergleichsbild konnte nicht eingebettet werden: {e}"
        if len(ok) > 1:
            notes.append(f"nur das erste Vergleichsbild verwendet: {ok[0]}")
        con = self._db()
        try:
            hits, total = self._similar(con, q, count + offset + len(excl) + 50, skip)
            if not hits:
                return ("Keine Embeddings in der Datenbank. Der Tagger muss mit EMBED=1 laufen "
                        "und die Spalte embedding füllen.")
            hits = [h for h in hits if h[0] not in excl][offset: offset + count]
            if not hits:
                return f"Keine (weiteren) ähnlichen Bilder zu {label}."
            hit_paths = [h[0] for h in hits]
            marks = ",".join("?" * len(hit_paths))
            tags = {r[0]: (r[1] or "") for r in con.execute(
                f"SELECT path, tags FROM images WHERE path IN ({marks})", hit_paths)}
        finally:
            con.close()
        lines = [f"Ähnlich zu {label}: {len(hits)} Treffer (von {total} Bildern mit Embedding)."]
        if notes:
            lines.append("Zugeordnet: " + "; ".join(notes))
        for p, s in hits:
            t = [x.strip() for x in tags.get(p, "").split(",") if x.strip()]
            lines.append(f"- {p} | Ähnlichkeit: {s:.3f} | Tags: {', '.join(t[:self.valves.TAGS_IN_RESULT]) or '-'}")
        return "\n".join(lines)

    async def show_images(self, paths: List[str], size_px: int = 0, __event_emitter__=None) -> str:
        """
        Zeigt dem Nutzer genau diese Bilder im Chat (in dieser Reihenfolge, in einer gemeinsamen
        Anzeige). Anzahl und Größe bestimmst du. Übergib alle gewünschten Bilder in EINEM Aufruf.
        Dadurch siehst DU die Bilder nicht, sie sind nur für den Nutzer (zum Ansehen: peek_images).
        Bilder erscheinen im Chat nur durch diesen Aufruf; Markdown-Bilder oder <img>-Tags mit
        Dateipfaden werden in Open WebUI nicht korrekt dargestellt.
        :param paths: Liste relativer Pfade aus Suchergebnissen (gekürzte Namen werden zugeordnet, wenn sie eindeutig sind)
        :param size_px: Bildgröße (längste Kante in Pixel, 64 bis 2048). Ohne Angabe 512.
        """
        ok, bad, notes = self._resolve(paths)
        if not ok:
            return f"Keine gültigen Bilder. Nicht gefunden: {'; '.join(bad) or '-'}"
        try:
            done = await self._display(ok, self._px(size_px), __event_emitter__)
        except Exception as e:
            return f"Anzeige fehlgeschlagen: {e}"
        msg = f"{len(done)} Bild(er) wurden im Chat angezeigt."
        if len(done) < len(ok):
            msg += f" (Anzeige-Limit {self.valves.MAX_SHOW}, {len(ok) - len(done)} nicht gezeigt)"
        if notes:
            msg += " Zugeordnet: " + "; ".join(notes)
        if bad:
            msg += f" Nicht gefunden: {'; '.join(bad)}"
        return msg

    def peek_images(self, paths: List[str], size_px: int = 0) -> str:
        """
        Lässt DICH die tatsächlichen Bilder ansehen (bis 12), z. B. um sie zu beschreiben, Details,
        Farben, Personen oder Szene zu erkennen oder Treffer zu prüfen. Bei einem Bild bekommst du das
        Bild, bei mehreren ein Übersichtsbild, auf dem oben links die Position in der übergebenen
        Liste steht (1 = erster Pfad). Dem Nutzer wird dadurch nichts angezeigt (dafür show_images).
        Mehrere Bilder bitte in EINEM Aufruf übergeben. Je weniger Bilder, desto mehr Details.
        :param paths: Liste relativer Pfade aus Suchergebnissen
        :param size_px: Kantenlänge pro Bild in Pixel (64 bis 2048). Ohne Angabe: bei einem Bild 640,
            bei mehreren automatisch so groß wie möglich auf dem Übersichtsbild.
        """
        ok, bad, _ = self._resolve(paths)
        ok = ok[:12]
        if not ok:
            return f"Keine gültigen Bilder. Nicht gefunden: {'; '.join(bad) or '-'}"
        try:
            if len(ok) == 1:
                p = self._abs(ok[0])
                px = max(64, min(int(size_px or self.valves.VIEW_SIZE), self.valves.MAX_SIZE))
                return _render(str(p), p.stat().st_mtime, px)
            n = len(ok)
            cols = min(n, 2 if n <= 4 else (3 if n <= 6 else 4))
            cell = max(64, min(int(size_px) if size_px else 896 // cols, 1024))
            rows = (n + cols - 1) // cols
            sheet = Image.new("RGB", (cols * cell, rows * cell), (30, 30, 30))
            draw = ImageDraw.Draw(sheet)
            fs = max(18, cell // 9)
            font = _font(fs)
            for i, rel in enumerate(ok):
                ox, oy = (i % cols) * cell, (i // cols) * cell
                with Image.open(self._abs(rel)) as im:
                    im = im.convert("RGB")
                    im.thumbnail((cell - 8, cell - 8))
                    sheet.paste(im, (ox + (cell - im.width) // 2, oy + (cell - im.height) // 2))
                label = str(i + 1)
                w = int(draw.textlength(label, font=font)) + 12
                draw.rectangle([ox, oy, ox + w, oy + fs + 10], fill=(0, 0, 0))
                draw.text((ox + 6, oy + 4), label, fill=(255, 230, 0), font=font)
            buf = io.BytesIO()
            sheet.save(buf, "JPEG", quality=85)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception as e:
            return f"peek_images failed: {e}"

    def browse_folder(self, folder: str, count: int, offset: int = 0, shuffle: bool = False) -> str:
        """
        Zeigt die Ordnerstruktur der Bibliothek: Unterordner mit Bildanzahl und Bilder dieses Ordners
        (einschließlich aller Unterordner). Zeigt dem Nutzer nichts an (dafür show_images).
        :param folder: Ordner relativ zur Bibliothek, leer = oberste Ebene (z. B. "Sommer")
        :param count: Wie viele Bilder aufgelistet werden
        :param offset: Überspringt die ersten N Bilder (zum Weiterblättern)
        :param shuffle: True wählt zufällige Bilder
        """
        folder = (folder or "").replace("\\", "/").strip("/ ")
        prefix = folder + "/" if folder else ""
        con = self._db()
        try:
            paths = [r[0] for r in con.execute("SELECT path FROM images WHERE path LIKE ? ESCAPE '\\' ORDER BY path",
                                               (_like_escape(prefix) + "%",))]
        finally:
            con.close()
        if not paths:
            return f"Nichts unter '{folder or '(Wurzel)'}' gefunden."
        subs, direct = Counter(), 0
        for p in paths:
            rest = p[len(prefix):]
            if "/" in rest:
                subs[rest.split("/")[0]] += 1
            else:
                direct += 1
        head = f"Ordner '{folder or '(Wurzel)'}': {len(paths)} Bilder insgesamt, {direct} direkt darin."
        if subs:
            head += " Unterordner: " + ", ".join(f"{k} ({v})" for k, v in sorted(subs.items())[:100])
        count = max(1, min(int(count), self.valves.MAX_LIST))
        pick = random.sample(paths, min(count, len(paths))) if shuffle else paths[max(0, offset): max(0, offset) + count]
        if not pick:
            return head + "\nKeine weiteren Bilder."
        return head + "\n" + "\n".join(f"- {p}" for p in pick)

    def find_files(self, text: str, count: int) -> str:
        """
        Einfache Suche wie im Explorer: Teile von Datei- oder Ordnernamen, auch mitten im Wort
        (z. B. "0612" in "IMG_20250612_1430.jpg"). Mehrere Teile, durch Leerzeichen getrennt,
        müssen alle im Pfad vorkommen. Durchsucht nur Pfade, keine Tags. Zeigt nichts im Chat an.
        :param text: Namensteil(e), z. B. "20250612" oder "Sommer HDR"
        :param count: Wie viele Treffer aufgelistet werden
        """
        frags = [f for f in re.split(r"\s+", (text or "").strip()) if f]
        if not frags:
            return "Kein Suchtext übergeben."
        count = max(1, min(int(count), self.valves.MAX_LIST))
        where = " AND ".join("path LIKE ? ESCAPE '\\'" for _ in frags)
        params = ["%" + _like_escape(f) + "%" for f in frags]
        con = self._db()
        try:
            total = con.execute(f"SELECT COUNT(*) FROM images WHERE {where}", params).fetchone()[0]
            rows = [r[0] for r in con.execute(f"SELECT path FROM images WHERE {where} ORDER BY path LIMIT ?", params + [count])]
        finally:
            con.close()
        if not rows:
            return "Keine Treffer."
        return f"{total} Treffer, aufgelistet {len(rows)}:\n" + "\n".join(f"- {p}" for p in rows)

    def lookup_tags(self, text: str = "", limit: int = 40) -> str:
        """
        Schlägt nach, welche Tags es in der Bibliothek wirklich gibt (mit Häufigkeit). Hilft dir,
        Begriffe des Nutzers (z. B. "Sommer") in vorhandene Tags zu übersetzen (z. B. "beach",
        "swimsuit"). Ohne Text: die häufigsten Tags.
        :param text: Wort oder Wörter, nach denen gesucht wird (englisch), leer = häufigste Tags
        :param limit: Wie viele Tags zurückgegeben werden
        """
        st = os.stat(self.valves.DB_PATH).st_mtime if Path(self.valves.DB_PATH).is_file() else None
        if not self._vocab_cache or self._vocab_cache[0] != st:
            con = self._db()
            try:
                c = Counter()
                for r in con.execute("SELECT tags, characters FROM images"):
                    for col in r:
                        for t in (col or "").split(","):
                            if t.strip():
                                c[t.strip()] += 1
            finally:
                con.close()
            self._vocab_cache = (st, c)
        c = self._vocab_cache[1]
        limit = max(1, min(int(limit or 40), 200))
        words = list(dict.fromkeys(self._toks(text)))
        if words:
            found = [(t, n) for t, n in c.items() if any(self._wm(set(self._toks(t)), w) for w in words)]
            found.sort(key=lambda x: -x[1])
        else:
            found = c.most_common()
        if not found:
            return "Keine passenden Tags gefunden."
        return f"{len(found)} Tags, die häufigsten:\n" + ", ".join(f"{t} ({n})" for t, n in found[:limit])
