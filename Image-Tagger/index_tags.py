"""WD14-Tagger: indexiert eine Bildbibliothek inkrementell in SQLite (FTS5)."""
import os, sqlite3, time
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from PIL import Image
from huggingface_hub import hf_hub_download

ROOT = Path(os.environ.get("MEDIA_ROOT", "/media"))
DB_PATH = os.environ.get("DB_PATH", "/data/library.db")
REPO = os.environ.get("TAGGER_REPO", "SmilingWolf/wd-vit-tagger-v3")
GEN_T = float(os.environ.get("GEN_THRESHOLD", "0.35"))
CHAR_T = float(os.environ.get("CHAR_THRESHOLD", "0.85"))
INTERVAL = int(os.environ.get("SCAN_INTERVAL", "0"))  # Sekunden, 0 = einmal scannen
REINDEX = os.environ.get("REINDEX", "0") == "1"      # 1 = alle Bilder neu taggen
EMBED = os.environ.get("EMBED", "1") == "1"          # 1 = SigLIP2-Embedding berechnen
EMBED_REPO = os.environ.get("EMBED_REPO", "onnx-community/siglip2-base-patch16-224-ONNX")
EMBED_FILE = os.environ.get("EMBED_FILE", "onnx/vision_model_quantized.onnx")
EMBED_SIZE = 224
COMMIT_EVERY = 25
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}

print(f"Lade Modell {REPO} ...", flush=True)
model_path = hf_hub_download(REPO, "model.onnx")
tags = pd.read_csv(hf_hub_download(REPO, "selected_tags.csv"))
names = tags["name"].str.replace("_", " ").tolist()
cats = tags["category"].to_numpy()  # 0 = general, 4 = character, 9 = rating

sess = ort.InferenceSession(model_path, providers=ort.get_available_providers())
print("Provider:", sess.get_providers(), flush=True)
inp = sess.get_inputs()[0]
size = inp.shape[1]

emb_sess = None
emb_inp = None
if EMBED:
    print(f"Lade Embedding-Modell {EMBED_REPO} ...", flush=True)
    emb_path = hf_hub_download(EMBED_REPO, EMBED_FILE)
    emb_sess = ort.InferenceSession(emb_path, providers=ort.get_available_providers())
    emb_inp = emb_sess.get_inputs()[0].name
    print("Embedding-Provider:", emb_sess.get_providers(), flush=True)


def _rgb(p: Path) -> Image.Image:
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, "WHITE")
    bg.alpha_composite(im)
    return bg.convert("RGB")


def prep(p: Path) -> np.ndarray:
    im = _rgb(p)
    s = max(im.size)
    sq = Image.new("RGB", (s, s), "WHITE")
    sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    sq = sq.resize((size, size), Image.BICUBIC)
    return np.asarray(sq, dtype=np.float32)[:, :, ::-1][None]  # BGR


def prep_embed(p: Path) -> np.ndarray:
    im = _rgb(p).resize((EMBED_SIZE, EMBED_SIZE), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return x.transpose(2, 0, 1)[None]  # RGB, NCHW


def embed(p: Path) -> bytes:
    out = emb_sess.run(None, {emb_inp: prep_embed(p)})
    v = out[1][0].astype(np.float32)  # pooler_output, 768-dim
    v /= np.linalg.norm(v) + 1e-12
    return v.tobytes()


def scan(db: sqlite3.Connection) -> None:
    known = {r[0]: (r[1], r[2] is not None)
             for r in db.execute("SELECT path, mtime, embedding FROM images")}
    seen, done, errors, embedded = set(), 0, 0, 0
    for p in ROOT.rglob("*"):
        if p.suffix.lower() not in EXTS or not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        seen.add(rel)
        mt = p.stat().st_mtime
        prev_mt, has_emb = known.get(rel, (None, False))
        if not REINDEX and prev_mt == mt:
            if not (EMBED and not has_emb):
                continue
            # Tags sind aktuell, nur das Embedding fehlt noch
            try:
                db.execute("UPDATE images SET embedding=? WHERE path=?",
                           (embed(p), rel))
            except Exception as e:
                errors += 1
                print("Fehler (Embedding):", rel, e, flush=True)
                continue
            embedded += 1
            if embedded % COMMIT_EVERY == 0:
                db.commit()
                print(f"{embedded} Embeddings nachgetragen ...", flush=True)
            continue
        try:
            probs = sess.run(None, {inp.name: prep(p)})[0][0]
            vec = embed(p) if EMBED else None
        except Exception as e:
            errors += 1
            print("Fehler:", rel, e, flush=True)
            continue
        gen = [names[i] for i in np.where((cats == 0) & (probs > GEN_T))[0]]
        chars = [names[i] for i in np.where((cats == 4) & (probs > CHAR_T))[0]]
        db.execute("DELETE FROM images_fts WHERE path=?", (rel,))
        db.execute("INSERT OR REPLACE INTO images(path, mtime, tags, characters, embedding) "
                   "VALUES(?,?,?,?,?)",
                   (rel, mt, ", ".join(gen), ", ".join(chars), vec))
        db.execute("INSERT INTO images_fts VALUES(?,?,?)",
                   (rel, ", ".join(gen), ", ".join(chars)))
        done += 1
        if done % COMMIT_EVERY == 0:
            db.commit()
            print(f"{done} neu indexiert ...", flush=True)

    removed = set(known) - seen
    for rel in removed:
        db.execute("DELETE FROM images WHERE path=?", (rel,))
        db.execute("DELETE FROM images_fts WHERE path=?", (rel,))
    db.commit()
    print(f"Scan fertig: {done} neu/geändert, {embedded} Embeddings nachgetragen, "
          f"{len(removed)} entfernt, {errors} Fehler, {len(seen)} gesamt.", flush=True)


def main() -> None:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS images(path TEXT PRIMARY KEY, mtime REAL, tags TEXT, characters TEXT);
    CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(path, tags, characters);
    """)
    cols = {r[1] for r in db.execute("PRAGMA table_info(images)")}
    if "embedding" not in cols:
        db.execute("ALTER TABLE images ADD COLUMN embedding BLOB")
        db.commit()
        print("Spalte embedding hinzugefügt.", flush=True)
    if not ROOT.is_dir():
        raise SystemExit(f"Medienordner {ROOT} nicht gefunden (Mount prüfen).")
    while True:
        scan(db)
        if INTERVAL <= 0:
            break
        print(f"Nächster Scan in {INTERVAL}s", flush=True)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()