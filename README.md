# Ai-Development

Sammlung von Werkzeugen rund um lokale KI-Modelle: Bildindexierung, LLM-Agent-Erweiterungen,
Bildgenerierung, Bildanalyse und Websuche. Die Dienste laufen in Docker-Containern und sind für
den Einsatz mit [Open WebUI](https://github.com/open-webui/open-webui) gedacht.

## Ordnerübersicht

| Ordner | Zweck |
| --- | --- |
| [Image-Tagger/](Image-Tagger/) | Indexiert eine Bildbibliothek mit Danbooru-Tags in SQLite |
| [LLM-Agent/](LLM-Agent/) | Tools und Filter, die einen LLM-Agenten in Open WebUI erweitern |
| [Stable-Diffusion/](Stable-Diffusion/) | ComfyUI-Workflows zum Erstellen und Bearbeiten von Bildern (3D und Video geplant) |
| [WG/](WG/) | Bewertung der Attraktivität einer Person über mehrere Sub-Modelle |
| [searxng/](searxng/) | Websuche für den Agenten |
| [data/](data/) | Gemeinsame SQLite-Datenbank (`library.db`) |

---

## Image-Tagger

Taggt alle Bilder innerhalb eines Ordners mit Danbooru-Tags und speichert alles zusammen mit den
Pfadnamen in einer SQLite-Datenbank. Diese Datenbank dient als Index, um eine Medienbibliothek
durchsuchen zu können.

Indexiert werden vier Dinge pro Bild:

| Spalte | Inhalt |
| --- | --- |
| `path` | Pfad jedes Bildes, relativ zum Medienordner |
| `tags` | Danbooru-Tags (General-Tags), die das Modell erkennt |
| `characters` | erkannte Charaktere im Bild |
| `embedding` | SigLIP2-Bild-Embedding (768 × float32, L2-normalisiert, als BLOB) |

- [index_tags.py](Image-Tagger/index_tags.py) – lädt ein WD14-Tagger-Modell (ONNX) von Hugging
  Face, läuft rekursiv durch den Medienordner und schreibt die Tags in die Tabellen `images` und
  `images_fts` (FTS5-Volltextindex).
- Der Scan ist inkrementell: Unveränderte Bilder werden anhand von `mtime` übersprungen,
  gelöschte Dateien werden aus dem Index entfernt. `REINDEX=1` erzwingt ein neues Tagging.
- Der Tagger kann als Skript dauerhaft laufen: `SCAN_INTERVAL` in der [.env](.env) steuert das.
  Bei `0` wird einmalig gescannt und beendet, bei einem Wert größer `0` wird im Abstand dieser
  Sekunden erneut gescannt.
- Konfiguration über Umgebungsvariablen: `MEDIA_ROOT`, `DB_PATH`, `TAGGER_REPO`,
  `GEN_THRESHOLD`, `CHAR_THRESHOLD`, `SCAN_INTERVAL`, `REINDEX`, `EMBED`, `EMBED_REPO`,
  `EMBED_FILE`.
- `EMBED=1` (Standard) berechnet zusätzlich pro Bild ein SigLIP2-Embedding
  (`onnx-community/siglip2-base-patch16-224-ONNX`, quantisiertes Vision-Modell) und legt es in
  der Spalte `embedding` ab. Die Spalte wird bei bestehenden Datenbanken automatisch per
  `ALTER TABLE` ergänzt; fehlende Embeddings werden beim nächsten Scan nachgetragen, ohne die
  Tags neu zu berechnen. `EMBED=0` schaltet das Embedding ab.
- `CHAR_THRESHOLD` in der [.env](.env) legt fest, ab welcher Wahrscheinlichkeit ein Charakter als
  erkannt gilt. Höher = strenger, es werden weniger Charaktere zugeordnet.
- Der Tagger kann mit oder ohne GPU gestartet werden:
  [Dockerfile](Image-Tagger/Dockerfile) (CPU) bzw. [Dockerfile.gpu](Image-Tagger/Dockerfile.gpu)
  (NVIDIA, CUDA 12 + cuDNN 9).
- [docker-compose.yml](Image-Tagger/docker-compose.yml) startet den Tagger und zusätzlich
  `sqlite-web` als Datenbank-Browser unter <http://127.0.0.1:8081/>.
  [docker-compose.gpu.yml](Image-Tagger/docker-compose.gpu.yml) ist die GPU-Variante.

**Tipp für gute Ergebnisse:** Die Ordner schon vor dem Indexieren so gut wie möglich nach
Charakteren vorsortieren, z. B. alle Bilder von Ashley nach `/Ashley`. Das gilt besonders bei
realen Personen, weil der Tagger dort keine verlässlichen Charakter-Tags liefert und der Pfad
dann die Zuordnung übernimmt.

## LLM-Agent

Beinhaltet alles, was einen LLM-Agenten erweitert. Aktuell sind das Tools und Filter für
Open WebUI, die dort als Funktions-Erweiterung eingebunden werden.

### image_edit

[image_edit.py](LLM-Agent/image_edit.py) ruft ComfyUI auf, um Bilder aus dem Chat zu bearbeiten.
Dafür gibt es den ComfyUI-Workflow
[QwenMultiImageEdit.json](Stable-Diffusion/image/QwenMultiImageEdit.json), der Qwen Image Edit
nutzt und im API-Format in die Valve `WORKFLOW_JSON` kopiert wird.

Das Tool bietet vier Funktionen:

1. `edit_image` – bearbeitet ein einzelnes Bild. Das LLM schreibt den Prompt selbst, referenziert
   das Bild dynamisch über seine Nummer (siehe `image_number_filter`) und gibt zusätzlich das
   gewünschte Bildformat an (z. B. HD, Querformat).
2. `combine_images` – kombiniert zwei Bilder, ebenfalls über Referenznummern. Gleiche Eingaben
   wie bei `edit_image`.
3. `improve_image` – bessert ein Ergebnis nach, mit dem das LLM nicht zufrieden ist. Läuft wie
   `edit_image`, verlangt aber einen **geänderten** Prompt: Das Tool merkt sich zu jedem Ergebnis,
   mit welchem Prompt es erzeugt wurde (inklusive der Kette vorheriger Versuche), und lehnt einen
   bereits verwendeten Prompt ab. So kann das LLM nicht denselben Versuch wiederholen.
4. `peek_chat_images` – betrachtet Bilder, die das LLM gerade nicht sieht (z. B. ältere Uploads,
   die aus dem Kontext gefallen sind) oder wenn unklar ist, welche Nummer gemeint ist. Für das
   Ergebnis eines eigenen Edits ist es nicht nötig: Das kommt direkt im Tool-Ergebnis mit.

Das Tool prüft die Ergebnisse kritisch und startet normalerweise einen Zweitversuch, wenn das
Bild nicht den Anforderungen aus dem Chat entspricht (begrenzt durch `MAX_RETRIES`). Die
Ergebnisse werden über das Tool angezeigt, **nicht** über das LLM.

Den Fortschritt verfolgt das Tool über den WebSocket von ComfyUI (`/ws`), sodass der Nutzer
während der Bearbeitung den aktuellen Schritt sieht. Dafür wird das Paket `websockets` benötigt
(im Funktionskopf als `requirements` hinterlegt). Fehlt es oder kommt keine Verbindung zustande,
fällt das Tool automatisch auf das Abfragen von `/history` zurück.

Dazu gehört das Modell `Imageing` aus [WG/models.json](WG/models.json). Sein Systemprompt sagt
dem LLM, dass es das Tool benutzen soll, Bilder im Chat Nummern tragen und es das Ergebnis eines
Edits direkt im Tool-Ergebnis prüfen und bei Abweichung mit `improve_image` und geändertem Prompt
nachbessern soll. Außerdem stellt er klar, dass immer die aktuelle Nachricht zuerst zu beantworten
ist: Ist sie eine Frage, antwortet das LLM in Text und ruft kein Tool auf.

### image_number_filter

[image_number_filter.py](LLM-Agent/image_number_filter.py) indexiert bzw. referenziert die Bilder
aus dem Chatverlauf. Jedes Bild bekommt eine Nummer, sobald es im Chat landet – hochgeladene
Bilder, Bilder aus dem ComfyUI-Tool und auch Bilder, die das LLM als ungeeignet zurückstellt.
Die Bilder werden im Backend im Ordner `/edit_image` gespeichert. Ältere Uploads werden aus dem
Modellkontext genommen, die Nummer bleibt erhalten. Die letzte Nachricht wird ausdrücklich als
aktuelle markiert, damit das LLM eine Rückfrage beantwortet und nicht eine ältere Bildanweisung
erneut ausführt.

### media_library

[media_library.py](LLM-Agent/media_library.py) gibt Zugriff auf die Medienbibliothek aus
Image-Tagger. Es liest die `library.db` (nur lesend) und bietet drei Funktionen:

1. `search_images` – durchsucht die SQLite-Datenbank (Pfad, Tags und Characters) nach den
   Anforderungen aus dem Chat und gibt bis zu 8 Ergebnisse zurück.
2. `peek_images` – das LLM schaut sich die Bilder intern an, **ohne** sie anzuzeigen, um zu
   prüfen, welches Bild aus der Suche am besten geeignet ist.
3. `show_images` – zeigt bis zu 8 Bilder an, die das LLM als geeignet empfindet.

Dazu kommt `search_semantic`: eine semantische Suche über die SigLIP2-Embeddings aus der Spalte
`embedding`. Sie findet Bilder nach Bedeutung statt nach exakten Tags und ist damit auch für
Eigenschaften geeignet, die der Tagger nicht als Tag kennt (z. B. "slim", "chubby", "muscular",
Stimmung, Bildaufbau). Die Anfrage ist ein kurzer englischer Satz; die Treffer werden nach
Ähnlichkeit sortiert und mit ihren Tags zurückgegeben. Das Tool lädt dafür das Textmodell
(`onnx/text_model_quantized.onnx`) und den Tokenizer aus demselben HF-Repo wie der Tagger
(`EMBED_REPO`); die Abhängigkeiten `numpy`, `onnxruntime`, `tokenizers` und `huggingface_hub`
sind in Open WebUI bereits vorhanden.

Zusätzlich gibt es Werkzeuge wie `browse_folder`, `find_files` und `lookup_tags` (vorhandene Tags
nachschlagen). Geplant ist, `peek_images` mit `image_number_filter` zu verbinden, um auch alte
Bilder wieder referenzieren zu können.

Dazu gehört das Modell `Media Library` aus [WG/models.json](WG/models.json). Sein Systemprompt
weist das LLM an, die Tags nur als Schätzung zu behandeln, Bilder bei genauer Prüfung selbst mit
`peek_images` anzusehen und angezeigte Bilder nicht noch einmal im Chat auszugeben.

## Stable-Diffusion

Beinhaltet alles zum Erstellen und Bearbeiten von einem oder mehreren Bildern. Hier liegen die
ComfyUI-Workflows im API-Format, sortiert nach Kategorie. ComfyUI selbst läuft separat und wird
(noch) nicht über dieses Repo gestartet.

```text
Stable-Diffusion/
  image/    # Bild-Workflows (txt2img, img2img, Edit, Upscale, ...)
  video/    # Video-Workflows (geplant)
  3d/       # 3D-Workflows (geplant)
```

| Workflow | Kategorie | Zweck | Modelle |
| --- | --- | --- | --- |
| [QwenMultiImageEdit.json](Stable-Diffusion/image/QwenMultiImageEdit.json) | image | Ein oder zwei Bilder per Prompt bearbeiten bzw. kombinieren | `phr00tQwenImageEditRapid_v230.safetensors` |

Der Workflow wird in die Valve `WORKFLOW_JSON` des Tools
[image_edit.py](LLM-Agent/image_edit.py) kopiert, das ihn an ComfyUI schickt. Die Node-IDs im
Workflow müssen zu den Valves `IMAGE_NODE_ID`, `IMAGE2_NODE_ID`, `PROMPT_NODE_ID`,
`SEED_NODE_ID`, `OUTPUT_NODE_ID` und `SIZE_NODE_ID` passen.

## WG

Enthält eine Bewertungskette für Personen auf Bildern. Ein oberstes Modell ruft mehrere
Sub-Modelle auf, die jeweils einen eigenen Systemprompt haben und einen bestimmten Körperbereich
beschreiben. Jedes Sub-Modell gibt eine Bewertung von 0 bis 10 ab, das oberste Modell fasst sie
zu einer Gesamtbewertung zusammen. Bewertet wird die objektive Attraktivität, nicht das Gewicht.

Die drei Sub-Modelle der Kette:

| Modell | Bewertet |
| --- | --- |
| `Face-Estimate` | Hair/Face |
| `Upper-Body-Estimate` | Tits, Belly |
| `Lower-Body-Estimate` | Legs, Pelvis, Ass |

Das zusammenfassende Modell `Body-Estimate` bekommt das Bild und die Ergebnisse der drei
Sub-Modelle und gibt eine Gesamtbewertung von 0 bis 10 aus. Dabei vergibt es Boni: +1 für nackt
mit sichtbaren Nippeln (Tits), +1 für komplett freigelegte Vulva (Pelvis) und +1 für komplett
freigelegten Arsch (Ass). Die Punkte der Sub-Modelle bleiben unverändert. Ein `N/A` wird nicht
als 0 gewertet, sondern aus dem Durchschnitt ausgeschlossen.

- [Pipe-Body-EEstimation.py](WG/Pipe-Body-EEstimation.py) – Open-WebUI-Pipe, die das Bild an
  drei konfigurierbare Modelle schickt, deren Antworten als zusätzlichen Textblock an die
  Anfrage hängt und das Ergebnis von einem finalen Modell zusammenfassen lässt.
- [Pipe-Body-Estimation.json](WG/Pipe-Body-Estimation.json) – exportierte Fassung dieser Pipe
  zum Import in Open WebUI. Die Valves `MODEL_1_ID` bis `MODEL_3_ID` und `FINAL_MODEL_ID` sind
  im Export noch Platzhalter und müssen nach dem Import auf die Modell-IDs zeigen.
- [models.json](WG/models.json) – Export aller Modelle inklusive ihrer Systemprompts.

### Modelle

Alle Modelle in [models.json](WG/models.json) nutzen `gemma4-26b-a4b-qat-uncensored-hauhaucs-balanced-mtp`
als Basis.

| Modell | Rolle |
| --- | --- |
| `Face-Estimate` | Sub-Modell der Kette (Hair/Face) |
| `Upper-Body-Estimate` | Sub-Modell der Kette (Tits, Belly) |
| `Lower-Body-Estimate` | Sub-Modell der Kette (Legs, Pelvis, Ass) |
| `Body-Estimate` | Zusammenfassung der Kette (Gesamtwert + Boni + Durchschnitt) |
| `Belly-Estimate` | eigenständiges Sub-Modell für den Bauch, Ansatz für eine eigene Gewichtspipeline; noch nicht in der Kette verwendet |
| `Imageing` | Systemprompt für das Tool [image_edit.py](LLM-Agent/image_edit.py) |
| `Media Library` | Systemprompt für das Tool [media_library.py](LLM-Agent/media_library.py) |
| `Hot Girls` | eigenständiges NSFW-Persona-Modell |
| `Fat Girls` | eigenständiges NSFW-Persona-Modell |
| `MultiImageEdit` | deprecated |
| `ImageEdit` | deprecated (ersetzt durch `Imageing`) |

`Hot Girls` und `Fat Girls` gehören nicht zur Bewertungskette, sondern sind separate Modelle mit
eigenem Systemprompt für gezielte NSFW-Chats.

## searxng

Tool zur Websuche. [settings.yml](searxng/settings.yml) ist die Konfiguration der
SearXNG-Instanz; sie erbt die Standardeinstellungen und aktiviert den Bild-Proxy. Der Secret Key
kommt aus der `.env` (`SEARXNG_SECRET`), damit er nicht im Repo landet.

## Datenbank

[data/library.db](data/library.db) ist die gemeinsame SQLite-Datenbank. Image-Tagger schreibt
sie, das Tool `media_library.py` liest sie. Die Dateien `library.db-shm` und `library.db-wal`
gehören zum WAL-Modus von SQLite.

## Start

Alles zusammen starten (SearXNG, Open WebUI und Image-Tagger inkl. Datenbank-Browser):

```powershell
docker compose -f .\docker-compose.yml -f .\Image-Tagger\docker-compose.yml up -d
```

Für die GPU-Variante des Taggers stattdessen `.\Image-Tagger\docker-compose.gpu.yml` als zweite
Datei angeben. ComfyUI läuft separat und wird nicht mitgestartet.

1. [.env.init](.env.init) nach `.env` kopieren (`Copy-Item .env.init .env`) und anpassen:
   `MEDIA_DIR` (Pfad zur Bildbibliothek), `ROOT_DIR` (Repo-Pfad), `SEARXNG_SECRET`, dazu
   Schwellwerte (`GEN_THRESHOLD`, `CHAR_THRESHOLD`) und Scan-Intervall.
2. Der Image-Tagger baut beim ersten Start den Index in `data/library.db` auf. Den Inhalt kann
   man sich im Datenbank-Browser unter <http://127.0.0.1:8081/> ansehen.
3. [docker-compose.yml](docker-compose.yml) im Wurzelverzeichnis startet SearXNG
   (<http://localhost:8080>) und Open WebUI (<http://localhost:3000>). Open WebUI bekommt den
   Medienordner und `data/` als Mounts und nutzt SearXNG als Suchmaschine.
4. Die Dateien aus [LLM-Agent/](LLM-Agent/) und [WG/](WG/) in Open WebUI als Tools, Filter bzw.
   Pipes importieren und die Valves eintragen: Pfade zur Bibliothek, ComfyUI-URL, Workflow-JSON
   und Modell-IDs.

## Sync mit Open WebUI

Open WebUI speichert Tools, Filter und Modelle in seiner SQLite-Datenbank, nicht als Dateien.
Damit Änderungen an den Repo-Dateien nicht jedes Mal von Hand importiert werden müssen, gibt es
den Container `openwebui-sync` ([sync/](sync/)). Er beobachtet die in
[sync/mapping.json](sync/mapping.json) genannten Dateien und pusht Änderungen über die REST-API
von Open WebUI. Valves und Zugriffsrechte bleiben dabei erhalten.

Einmalig einrichten:

1. In Open WebUI unter **Admin -> Einstellungen -> API-Keys** die API-Keys aktivieren und einen
   Key erzeugen.
2. Den Key in der [.env](.env) als `OPENWEBUI_API_KEY` eintragen (alternativ
   `OPENWEBUI_EMAIL` und `OPENWEBUI_PASSWORD` für Login per Passwort).
3. Den Sidecar starten:

   ```powershell
   docker compose up -d openwebui-sync
   ```

Ab dann wird jede gespeicherte Änderung an den gemappten Dateien innerhalb von `SYNC_INTERVAL`
Sekunden nach Open WebUI gepusht. Manuell geht es auch:

```powershell
docker compose run --rm openwebui-sync python /sync/openwebui_sync.py --once
docker compose run --rm openwebui-sync python /sync/openwebui_sync.py --pull
```

`--pull` exportiert den aktuellen Stand aus Open WebUI zurück in die Repo-Dateien (z. B. um
Änderungen aus der Web-UI zu übernehmen).