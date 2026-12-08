# LLM Craft

Werkstatt für lokale Sprachmodelle: Modelle finden, prüfen, laden und ausführen, ohne dass etwas den Rechner verlässt. Das Konzept steht in [KONZEPT.md](KONZEPT.md).

Stand: **MVP 0.1** mit Kommandozeile (`llmcraft-cli`), erster Desktop-App (`llmcraft`) und **eigener Inferenz-Engine**. LLM Craft braucht weder Ollama noch LM Studio noch llama.cpp: Es lädt GGUF-Modelle selbst, tokenisiert, rechnet und stellt eine OpenAI-kompatible API bereit.

## Bauen

Rust 1.95 oder neuer (wie die Craft-Suite):

```powershell
cargo build --release
.\target\release\llmcraft-cli.exe doctor
.\target\release\llmcraft-cli.exe ui
```

Der erste Build dauert länger, weil die Desktop-App das Craft-Framework aus
[storytold/craft-libs](https://github.com/storytold/craft-libs) mitbaut.

## Desktop-App

`llmcraft` ist auf dem Craft-Framework gebaut wie DeckCraft und die übrigen Crafts (egui, `ShellApp`, `AppShell`):

- **Start:** Kennzahlen (freier Grafikspeicher, geladenes Modell, Modelle, Chats), je Modell eine Kachel, die den Chat damit öffnet, die letzten Chats und laufende Downloads.
- **Bibliothek:** Modelle aller Backends, Suche auf Hugging Face, Dateien eines Repos mit Hardware-Ampel je Quantisierung und Kontextlänge, Download mit Fortschritt.
- **Chat:** links die gespeicherten Chats (öffnen, neu, löschen), in der Mitte Verlauf, Phasen des Sendevorgangs, Denkschritte (live, danach eingeklappt), Messwerte; rechts Einstellungen für System-Prompt, Temperatur, Kontext, GPU und Denkschritte. Unterbrochene, abgebrochene oder gescheiterte Antworten zeigen ihren halben Text mit Grund und einem Knopf „Neu generieren“.
- **System:** Backends, GPUs, Arbeitsspeicher und Ordner, wie `doctor`.
- **Statusleiste:** VRAM der Inferenz-GPU, Warnung, wenn der Treiber Grafikspeicher in den System-RAM auslagert, und der Zustand der Backends.

Starten:

```powershell
llmcraft-cli ui
```

Verknüpfung auf dem Desktop und im Startmenü (unter Linux ein `.desktop`-Eintrag):

```powershell
llmcraft-cli install-shortcut
```

`--no-desktop`, `--no-start-menu` und `--remove` steuern, was angelegt oder entfernt wird. Die Verknüpfung zeigt auf die `llmcraft.exe` neben der CLI, also am besten einen Release-Build nehmen.

## Befehle

| Befehl | Was er tut |
|---|---|
| `doctor` | prüft Backends, GPU, Speicher, Modellordner, Hugging Face und die Web-Recherche; nennt, was fehlt |
| `models` | alle Modelle aller Backends in einer Liste (`--backend` filtert) |
| `search <text>` | GGUF-Repos auf Hugging Face suchen |
| `files <besitzer/repo>` | alle GGUF-Dateien eines Repos mit Hardware-Check je Quantisierung |
| `info <ziel>` | Metadaten einer GGUF-Datei, auch auf Hugging Face ohne Download (HTTP-Range) |
| `fit <ziel> [--ctx N] [--kv f16\|q8_0\|q4_0]` | passt das Modell in den Grafikspeicher? |
| `pull <besitzer/repo> [--quant Q4_K_M]` | herunterladen, fortsetzbar, mit SHA-256-Prüfung |
| `run <modell> [-p "Frage"]` | chatten; ohne `-p` interaktiv |
| `bench <modell> --ctx 2048,8192 [--gen 128] [--reps 3]` | misst Prompt-Verarbeitung und Generierung (Tokens/s) und die Zeit bis zum ersten Token je Kontextlänge, mit Median und Streuung |
| `run [<modell>] --chat <nr\|neu>` | in einen gespeicherten Chat schreiben bzw. ihn fortsetzen; ohne Modell gilt das des Chats |
| `chats [list\|show <nr>\|delete <nr>]` | gespeicherte Chats auflisten, zeigen, löschen |
| `serve [--port 11500]` | OpenAI-kompatibler API-Server für andere Crafts und Werkzeuge |
| `monitor [--record datei.jsonl]` | Auslastung von CPU, RAM und GPU laufend, dazu die Prozesse, die am meisten brauchen (Inferenz-Dienste immer); `--record` hängt jede Messung als JSON-Zeile an |
| `ui` | startet die Desktop-App |
| `install-shortcut` | Verknüpfungen für die Desktop-App anlegen oder entfernen |

`<ziel>` ist eine GGUF-Datei, ein lokales Modell (`llmcraft/name`) oder ein Hugging-Face-Repo. Jeder Befehl antwortet mit `--json` maschinenlesbar, `run --json` gibt ein Ereignis pro Zeile aus.

Bei `run` geht die Antwort nach stdout. Phasen, Denkschritte und Messwerte gehen nach stderr, damit sich die Antwort sauber weiterleiten lässt.

### Bench

```powershell
llmcraft-cli bench ollama/qwen3:8b --ctx 2048,8192 --gen 128 --reps 3
```

Gemessen wird über dieselbe Schnittstelle wie beim Chatten, also für jedes Backend gleich. Je Kontextlänge lädt zuerst ein Aufwärmlauf das Modell (zählt nicht) und misst, wie viele Tokens ein Füllwort ergibt. Danach füllt jeder Lauf den Kontext zu gut zwei Dritteln mit einem Prompt und lässt `--gen` Tokens erzeugen. Jeder Prompt beginnt anders, damit kein Prompt-Cache greift; bei der eigenen Engine kommen nur die ersten Tokens der Chat-Vorlage aus dem Cache, das steht als Hinweis unter der Tabelle. Die Tabelle zeigt den Median über die Läufe und die relative Standardabweichung, `--json` alle Einzelläufe mit Median, Min, Max und Standardabweichung. Was ein Backend nicht meldet, bleibt `—` mit Grund. Kontext 0, eine Länge über der Trainingslänge des Modells oder zu wenig Platz neben `--gen` werden mit Grund abgelehnt. LM Studio nimmt die Kontextlänge nur beim Laden an und lehnt eine Bench deshalb ab. Diagramme in der App folgen später.

## Gespeicherte Chats

Die Desktop-App speichert jeden Chat, die CLI mit `run --chat`. Alles liegt in einer SQLite-Datei im Datenverzeichnis: `<LLMCRAFT_HOME>/chats.sqlite3`, ohne `LLMCRAFT_HOME` also z. B. `%LOCALAPPDATA%\llmcraft\chats.sqlite3` oder `~/.local/share/llmcraft/chats.sqlite3`. Die Datenbank ist die Wahrheit:

- Die Frage wird gespeichert, **bevor** die Anfrage rausgeht.
- Die Antwort wird während des Streams fortgeschrieben, höchstens alle 300 ms. Text und Denkschritte liegen getrennt, die Messwerte kommen am Ende dazu. Denkschritte gehen nie in den nächsten Prompt, Fragen mit gescheiterter Antwort auch nicht.
- Ein Fehler wird mit Grund gespeichert, ein Abbruch (Stopp, Strg+C) als `cancelled` mit dem Text bis dahin.
- Beim Start markieren App und CLI hängengebliebene Antworten als `interrupted`; der halbe Text bleibt. Als hängengeblieben gilt eine laufende Antwort, die seit 30 s nicht fortgeschrieben wurde. Eine laufende Antwort schreibt mindestens bei jedem Herzschlag (alle 10 s Stille), so stören sich App und CLI nicht gegenseitig.

- Jede Antwort speichert, womit sie angefragt wurde: Sampling (auch `top_k`, `min_p`, Wiederholungsstrafe), Ladeoptionen (auch `keep_alive`) und Denkschritte, als JSON, damit nichts verloren geht.
- Tool-Aufrufe des Modells stehen bei der Antwort (`tool_calls`), Tool-Ergebnisse sind eigene Nachrichten mit der Rolle `tool` und `tool_call_id`; beides geht wieder in den nächsten Prompt.

Jede Nachricht kennt ihre Vorgängerin (`parent_id`); der Verlauf ist der Pfad von der jüngsten Nachricht zurück. Verzweigte Verläufe lassen sich so später ohne neues Schema ergänzen. „Neu generieren“ ersetzt derzeit die gescheiterte Antwort. Der Stand des Schemas steht in `PRAGMA user_version`; ältere Dateien werden beim Öffnen migriert, eine Datei einer neueren Version wird mit Grund abgelehnt statt Felder zu verlieren.

```powershell
llmcraft-cli run llmcraft/qwen2.5-0.5b --chat neu -p "Wie hoch ist die Zugspitze?"
llmcraft-cli chats
llmcraft-cli run --chat 1 -p "Und der Watzmann?"
llmcraft-cli chats show 1
```

## Eigene Inferenz-Engine

Die Crate `llmc-infer` ist in reinem Rust geschrieben und läuft im selben Prozess wie App oder CLI. Fremde Programme, C++ oder einen Hintergrund-Dienst braucht sie nicht.

- **GGUF direkt:** speicherabgebildet geladen (auch geteilte Dateien), ohne Kopie und ohne Umwandlung.
- **Quantisierungen:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, also alle gängigen Dateien von Q2_K bis Q8_0. IQ-Formate fehlen noch.
- **Architekturen:** Llama (auch Mistral, SmolLM 1/2 …), Qwen 2/2.5/3, Phi-3, Gemma 1/2/3. Mixture-of-Experts noch nicht.
- **Prüfung beim Laden:** Jede Tensorform wird gegen die Metadaten geprüft. Eine defekte oder unpassende Datei scheitert mit einer Meldung, nicht mitten in der Rechnung. Stürzt eine Rechnung doch ab, wird das Modell entladen und die nächste Anfrage lädt es frisch.
- **Tokenizer:** Byte-BPE (Qwen, Llama 3, SmolLM, Mistral Nemo/Tekken, GPT-2) und SentencePiece (Llama 2, Mistral, Gemma, Phi-3) aus den GGUF-Metadaten. Nutzertext kann keine Steuertokens einschleusen. Kennt die Engine die Vorzerlegung eines Modells nicht, sagt sie das beim Laden, statt stillschweigend abzuweichen.
- **Chat-Vorlagen:** ChatML, Llama 3, Gemma, Phi-3/4, Mistral (drei Varianten), Llama 2, DeepSeek R1, Granite. Erkannt wird an der Vorlage in der Datei, der Prompt wird selbst gebaut.
- **Denkschritte:** `<think>…</think>` wird getrennt gestreamt. Bei Qwen 3 lässt sich das Denken abschalten.
- **Tool-Aufrufe:** Tool-Definitionen kommen im Wortlaut der Modellvorlage ins Prompt, Aufrufe werden aus der Ausgabe gelesen und als eigenes Ereignis (`tool_call`) gemeldet. Unterstützt sind JSON in `<tool_call>` (Qwen 2.5/3 und andere ChatML-Modelle) und Llama 3.1 und neuer. Andere Vorlagen, auch das XML-Format von Qwen 3.5 und Qwen3-Coder, lehnen Tools mit Grund ab. Schemas und Tool-Ergebnisse gehen als Text ins Prompt und können keine Steuertokens einschleusen. Was sich nicht als Aufruf lesen lässt, bleibt Antworttext. Die Adapter `llamacpp`, `ollama` und `lmstudio` reichen Tools und Aufrufe im Format ihres Servers durch.
- **Sampling:** Temperatur, top-k, top-p, min-p, Wiederholungsstrafe, Seed, Stopptexte.
- **KV-Cache-Wiederverwendung:** Bei Folgefragen wird nur der neue Teil des Verlaufs gerechnet.
- **Embeddings:** für Decoder-Embedding-Modelle der unterstützten Architekturen (z. B. Qwen3-Embedding). Wie llama.cpp: Zustände nach der letzten Normierung, zusammengefasst nach `pooling_type` aus der Datei (`mean`, `cls`, `last`), dann L2-normiert; BOS und EOS kommen dazu, wenn das Modell sie will. Chat-Modelle (ohne `pooling_type`), Reranker und Modelle mit bidirektionaler Aufmerksamkeit werden mit Grund abgelehnt, ebenso Encoder wie BERT oder nomic-bert: die gehen über LM Studio, Ollama oder `llama-server`.
- **Abbrechen:** Hört niemand mehr zu (Client getrennt, App geschlossen), endet die Rechnung, auch schon während des Prompts.
- **Rechnen:** auf der CPU, parallel über die physischen Kerne (auf Apple Silicon die Leistungskerne), mit handgeschriebenen Kernen für AVX2 (x86-64) und NEON (ARM64). Ein SIMD-Kern wird nur genutzt, wenn er beim Start denselben Wert liefert wie der einfache Code; sonst rechnet die Engine portabel weiter. Gewichte bleiben quantisiert, die Aktivierungen werden blockweise auf int8 gebracht.

Geprüft gegen llama.cpp: Der Tokenizer liefert bei allen Testdaten von llama.cpp dasselbe Ergebnis (Qwen 2, Qwen 3.5, Llama 3, Llama 2, Phi-3, GPT-2, dazu SmolLM und Tekken mit eigenen Grenzfällen). Die Logits stimmen für alle sieben Architekturen überein, und bei allen Quantisierungen liegt die Engine gegenüber den exakt entpackten Gewichten mindestens so nah wie llama.cpp.

Diese Vergleiche laufen als Tests mit (`cargo test -p llmc-infer`): Winzige Modelle aller Architekturen werden im Test erzeugt und gegen Referenz-Logits aus llama.cpp gerechnet, jeder Quantisierungstyp gegen Zeilen, die llama.cpp quantisiert und gguf-py entpackt hat. Die Referenzdaten liegen unter `crates/llmc-infer/tests/data` und lassen sich mit `tests/tools/make_reference.py` erneuern. Prompts mit Tools lassen sich gegen die Jinja-Vorlage eines Modells prüfen: `examples/tools_render.rs` und `tests/tools/tools_render.py` rendern denselben Verlauf (für Qwen 2.5, Qwen 3, Llama 3.1 und 3.2 zeichengleich). Werkzeuge für echte Modelle (Logits vergleichen, Tempo messen) liegen unter `crates/llmc-infer/examples/`. Die CI baut und testet auf Linux (x86-64 und ARM64), macOS (Apple Silicon) und Windows.

**Tempo:** Die Engine ist auf Korrektheit und Übertragbarkeit gebaut, nicht auf Höchsttempo. llama.cpp ist auf derselben CPU derzeit um ein Mehrfaches schneller (gemessen auf einem AVX-512-Rechner mit einem kleinen Testmodell: etwa 4- bis 8-mal). Wer das Tempo braucht, nimmt bis auf Weiteres `llama-server` als optionales Backend. `cargo run -p llmc-infer --release --example bench -- modell.gguf` misst es auf dem eigenen Rechner.

Noch nicht dabei: Rechnen auf der GPU. Bis dahin kann ein vorhandener `llama-server` als optionales Backend die GPU übernehmen.

## MCP-Server

`llmcraft-mcp` macht LLM Craft für Agents steuerbar, in derselben Form wie die anderen Crafts der ArtCraft-Suite (Protokoll über `craft-mcp-server` aus den craft-libs). Er spricht MCP über stdio:

| Werkzeug | Zweck |
|---|---|
| `list_commands` | alle Befehle mit Parameter-Schema und Wirkung (`read`, `network`, `load`, `files`) |
| `run_command` | einen Befehl ausführen |
| `batch` | mehrere Befehle nacheinander, Halt beim ersten Fehler |
| `chat` | ein lokales Modell antworten lassen (Kurzform für `chat.send`) |

Befehle (über `run_command` oder `batch`):

| Befehl | Wirkung | Zweck |
|---|---|---|
| `app.links` | `read` | Quellcode und Links der ArtCraft-Suite |
| `app.doctor` | `network` | Backends, GPU, Speicher, Modellordner, Hugging Face und Web-Recherche prüfen |
| `models.list` | `read` | alle Modelle aller Backends |
| `models.info` | `network` | Metadaten einer GGUF-Datei, lokal oder auf Hugging Face per HTTP-Range |
| `models.fit` | `network` | passt das Modell bei `context_length` und `kv`? Ampel mit Grund, auch „nicht abschätzbar“ |
| `models.pull` | `files` | Variante eines Repos herunterladen: fortsetzbar, mit SHA-256-Prüfung, Fortschritt und Abbruch |
| `models.load` | `load` | Modell vorwärmen, mit `keep_alive` oder angeheftet |
| `models.unload` | `load` | Speicher eines geladenen Modells freigeben |
| `models.pin` | `load` | geladenes Modell anheften: wird nicht verdrängt und läuft nicht ab |
| `models.unpin` | `load` | angeheftetes Modell lösen |
| `models.embed` | `load` | Embedding-Vektoren je Text |
| `hub.search` | `network` | GGUF-Repos auf Hugging Face suchen |
| `hub.files` | `network` | GGUF-Varianten eines Repos mit Hardware-Ampel |
| `chat.send` | `load` | ein lokales Modell antworten lassen |
| `bench.run` | `load` | Prompt- und Generierungstempo je Kontextlänge messen |
| `web.search` | `network` | Websuche über die lokale SearXNG-Instanz (nur mit `LLMCRAFT_SEARXNG`) |
| `web.fetch` | `network` | Seite abgesichert abrufen und als Text liefern (nur mit `LLMCRAFT_WEB_FETCH=1`) |

Schickt der Client bei `tools/call` ein `_meta.progressToken` mit, melden lange Befehle Fortschritt über `notifications/progress`: `models.pull` die übertragenen Bytes samt Gesamtgröße, `chat.send` Phasen (lädt Modell, liest Prompt, schreibt) und erzeugte Textstücke. `notifications/cancelled` bricht einen laufenden oder noch wartenden Aufruf ab; er bekommt dann keine Antwort. Ein abgebrochener `models.pull` setzt beim nächsten Aufruf an derselben Stelle fort.

Sie liegen im Crate `llmc-commands` und lassen sich auch direkt aus Rust aufrufen (typisierte Funktionen wie `llmc_commands::chat` oder `llmc_commands::pull`). Die CLI-Befehle `search`, `files`, `info`, `fit` und `pull` nutzen dieselben Funktionen.

Einbinden, z. B. in Claude Code:

```powershell
claude mcp add llmcraft -- C:\Pfad\zu\llmcraft-mcp.exe
```

## Web-Recherche

Websuche und Seitenabruf (Crate `llmc-web`) sind standardmäßig aus. Die Befehle `web.search` und `web.fetch` lehnen dann mit Grund ab.

* **Suche** (`web.search`): über eine lokale [SearXNG](https://docs.searxng.org/)-Instanz, deren Adresse in `LLMCRAFT_SEARXNG` steht. LLM Craft nutzt deren JSON-API; in der `settings.yml` von SearXNG muss dafür `json` unter `search.formats` stehen. Zurück kommen Titel, URL und Ausschnitt, höchstens 20 Treffer (Vorgabe 5).
* **Seitenabruf** (`web.fetch`): nur mit `LLMCRAFT_WEB_FETCH=1`. Erlaubt sind `http` und `https`. Den Namen löst LLM Craft selbst auf und prüft **jede** aufgelöste IP. Verbunden wird dann genau mit diesen Adressen, SNI und `Host` bleiben der Name. So greift kein DNS-Rebinding zwischen Prüfung und Verbindung. Umleitungen folgt der Abruf selbst, höchstens 5, und prüft jedes Ziel neu. Gelesen werden höchstens 2 MB in höchstens 20 Sekunden. HTML wird zu schlichtem Text, ohne Skripte und Stile. Ein System-Proxy wird nicht benutzt.
* **Gesperrt** sind Loopback, private Netze (RFC 1918), Link-Local, Cloud-Metadaten (`169.254.169.254`, `fd00:ec2::254`), `100.64.0.0/10` (CGNAT/Tailscale), Multicast, unspezifizierte, reservierte und Dokumentationsadressen, IPv6-ULA, IPv6-Link-Local sowie IPv6-Adressen, die eine gesperrte IPv4-Adresse einbetten (gemappt, NAT64, 6to4).

`doctor` zeigt im Abschnitt „Recherche“, ob SearXNG gesetzt und erreichbar ist und ob der Seitenabruf freigegeben ist. Die Freigabe jedes einzelnen Aufrufs durch den Nutzer kommt mit der Agent-Schleife.

## Backends

| Backend | Modelle | Voraussetzung |
|---|---|---|
| `llmcraft` | eigene GGUF-Dateien und der LM-Studio-Modellordner (ohne Kopie) | keine: die eigene Engine |
| `llamacpp` | dieselben Dateien, gerechnet von `llama-server` (z. B. auf der GPU) | optional: `llama-server` aus [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) in `%LOCALAPPDATA%\llmcraft\bin`, im `PATH` oder per `LLMCRAFT_LLAMA_SERVER` |
| `ollama` | was Ollama installiert hat | optional: laufendes Ollama (`OLLAMA_HOST`) |
| `lmstudio` | was LM Studio installiert hat | optional: laufender LM-Studio-Server (`LMSTUDIO_URL`) |

Modellnamen tragen das Backend als Präfix (`llmcraft/Qwen3-8B-Q4_K_M`, `ollama/qwen3:8b`). Ohne Präfix wird ein Name aufgelöst, solange er eindeutig ist. Ist dieselbe Datei über mehrere Backends erreichbar, gewinnt die eigene Engine. Alte Namen mit `llamacpp/` laufen ohne `llama-server` automatisch über die eigene Engine.

**Sampling:** Temperatur, top-p, top-k, min-p, Wiederholungsstrafe (`repeat_penalty`) mit Fenster (`repeat_last_n`), Seed, Höchstzahl der Tokens und Stopptexte gelten für alle Backends: in der Werkbank (Inspector, „Sampling: eigene Werte“), bei `run` (`--top-k`, `--min-p`, `--repeat-penalty`, `--repeat-last-n` …), in `chat.send` und in `serve`. Nicht gesetzt heißt immer: Vorgabe des Backends. Werte außerhalb ihrer Grenzen werden abgelehnt (etwa top-p und min-p nur zwischen 0 und 1, Wiederholungsstrafe größer als 0 und höchstens 10). LM Studio kennt weder min-p noch das Fenster der Strafe; eine Anfrage damit wird mit Grund abgelehnt, statt die Werte still zu übergehen.

Embedding-Modelle stehen mit `embedding: true` in der Liste (`models --json`, `models.list`), in der Tabelle als „Embedding“. Embeddings rechnen alle vier Backends: die eigene Engine für Decoder-Modelle (siehe oben), Ollama über `/api/embed` (zu lange Texte werden abgelehnt statt gekürzt), LM Studio über seinen Embeddings-Endpunkt und `llama-server` in einem eigenen, mit `--embeddings` gestarteten Prozess (nur für Dateien, die laut GGUF-Kopf Embedding-Modelle sind). Die Messwerte nennen Tokens, Zeiten, Pooling und ob die Vektoren normiert sind; was ein Backend nicht meldet, steht dort mit Grund.

Die fremden Backends sind reine Umstiegshilfen. Laufen sie nicht, erscheint das nur als Hinweis und blockiert nichts.

## Mehrere Modelle gleichzeitig

Die eigene Engine hält mehrere Modelle zugleich im Speicher, höchstens `LLMCRAFT_MAX_MODELS` (Vorgabe 3) und höchstens `LLMCRAFT_MODEL_MEMORY` GiB (Vorgabe: drei Viertel des Arbeitsspeichers; gezählt werden Dateigröße und KV-Cache). Ist kein Platz, wird das am längsten unbenutzte Modell entladen, das weder angeheftet ist noch gerade rechnet. Sind alle übrigen angeheftet, wird die Anfrage mit Grund abgelehnt.

* **Warteschlange:** Anfragen an dasselbe Modell laufen nacheinander. Wer wartet, bekommt die Phase `queued` mit seinem Platz („Platz 2 in der Warteschlange dieses Modells“). Anfragen an verschiedene Modelle laufen parallel und teilen sich die Rechen-Threads; so muss eine kurze Frage an ein kleines Modell nicht auf eine lange Antwort eines großen warten.
* **Haltedauer (`keep_alive`):** Sekunden, die ein Modell nach der letzten Anfrage geladen bleibt, höchstens ein Tag, Vorgabe 5 Minuten. `0` entlädt gleich nach der Antwort. Ohne Angabe behält ein geladenes Modell seine bisherige Haltedauer. Negative Werte („für immer“) werden abgelehnt, dafür gibt es das Anheften.
* **Anheften:** Ein angeheftetes Modell wird weder verdrängt noch läuft es ab. `models.unload` entlädt es trotzdem.
* **Vorwärmen:** `models.load` lädt ein Modell, ohne zu antworten, optional mit `keep_alive` und `pin: true`.

`models.list` zeigt je geladenem Modell Kontext, Restlaufzeit (`keep_alive_remaining_s`) und ob es angeheftet ist. Das wirkt nur in einem Prozess, der weiterläuft (Desktop-App, `serve`, MCP-Server); ein einzelner CLI-Aufruf lädt und endet.

| Backend | mehrere Modelle | `keep_alive` | Vorwärmen / Entladen | Anheften |
|---|---|---|---|---|
| `llmcraft` | ja | ja | ja | ja |
| `llamacpp` | nein: bewusst ein `llama-server`, der den Grafikspeicher nicht mit einem zweiten teilen muss; ein anderes Modell ersetzt ihn | abgelehnt | ja | abgelehnt |
| `ollama` | wie Ollama es hält | durchgereicht | ja (über `/api/generate`) | über `keep_alive: -1`; Lösen setzt 5 Minuten |
| `lmstudio` | wie LM Studio es hält | abgelehnt | abgelehnt (`lms load` / `lms unload`) | abgelehnt |

## API-Server

```powershell
llmcraft-cli serve                       # http://127.0.0.1:11500/v1
llmcraft-cli serve --host 0.0.0.0 --token geheim   # im Heimnetz, nur mit Token
```

OpenAI-kompatibel: `GET /v1/models`, `POST /v1/chat/completions` mit und ohne Streaming, `POST /v1/embeddings`. Als Zusatzfeld nimmt `chat/completions` `keep_alive` an (Sekunden oder `30s`, `5m`, `2h`, wie bei Ollama). `/v1/models` nennt je Modell zusätzlich `state` (`loaded`/`not_loaded`), `context_length`, `pinned` und `keep_alive_remaining_s`. Denkschritte kommen getrennt als `reasoning_content`, `stream_options.include_usage` liefert die Tokenzahlen. `stop` wird unterstützt, dazu wie bei llama-server und vLLM die Zusatzfelder `top_k` (`-1` oder `0` = aus), `min_p`, `repeat_penalty` (oder `repetition_penalty`) und `repeat_last_n`. Nicht unterstützte Parameter, die das Ergebnis ändern würden (`n > 1`, `tools`, `logprobs`, `response_format` außer Text, Bilder, `frequency_penalty` und `presence_penalty` ungleich 0), werden mit `400` und Grund abgelehnt, ebenso Werte außerhalb ihrer Grenzen oder vom falschen Typ. Unbekannte Zusatzfelder werden toleriert.

`/v1/embeddings` nimmt `input` als Text oder Liste von Texten und liefert die Vektoren als `float` oder mit `encoding_format: "base64"` (f32, Little Endian), dazu `usage.prompt_tokens`. Token-Listen als `input` und `dimensions` werden mit `400` abgelehnt, ebenso Modelle, die keine Embedding-Modelle sind.

```powershell
curl.exe http://127.0.0.1:11500/v1/embeddings -H "Content-Type: application/json" -d '{\"model\": \"lmstudio/text-embedding-nomic-embed-text-v1.5@q8_0\", \"input\": [\"Hallo Welt\"]}'
```

Auf localhost muss der `Host`-Kopf der Anfrage zu localhost passen; das schützt vor Webseiten, die den Browser per DNS-Rebinding auf den lokalen Server lenken. Trennt ein Client die Verbindung, endet die Rechnung.

Hinweis für Windows: Ein geladenes Modell ist als Datei gesperrt und lässt sich erst nach dem Entladen (`models.unload`, Ablauf der Haltedauer oder Programm beenden) löschen oder überschreiben.

## Umgebungsvariablen

| Variable | Bedeutung |
|---|---|
| `LLMCRAFT_HOME` | Datenverzeichnis (Vorgabe: `%LOCALAPPDATA%\llmcraft`) |
| `LLMCRAFT_MODELS` | Modellordner (Vorgabe: `<home>\models`) |
| `LLMCRAFT_LLAMA_SERVER` | Pfad zu `llama-server` (optional) |
| `LLMCRAFT_API_TOKEN` | Token für `serve` |
| `LLMCRAFT_MAX_MODELS` | höchstens so viele gleichzeitig geladene Modelle der eigenen Engine (Vorgabe 3, höchstens 16) |
| `LLMCRAFT_MODEL_MEMORY` | Speichergrenze dafür in GiB (Vorgabe: drei Viertel des Arbeitsspeichers) |
| `LLMCRAFT_THREADS` | Rechen-Threads der eigenen Engine (Vorgabe: physische Kerne, auf Apple Silicon die Leistungskerne) |
| `LLMCRAFT_NO_SIMD` | gesetzt: eigene Engine ohne AVX2-/NEON-Kern (zur Fehlersuche) |
| `RAYON_NUM_THREADS` | Rechen-Threads der eigenen Engine (Vorgabe: alle Kerne) |
| `HF_TOKEN` | Token für geschützte Hugging-Face-Repos |
| `LLMCRAFT_SEARXNG` | Adresse einer lokalen SearXNG-Instanz für `web.search`, z. B. `http://localhost:8888` (ohne: Websuche aus) |
| `LLMCRAFT_WEB_FETCH` | `1`: Seitenabruf `web.fetch` freigeben (Vorgabe: aus) |
| `OLLAMA_HOST`, `LMSTUDIO_URL` | Adressen der Fremd-Backends |
| `NO_COLOR` | Farben abschalten |

## Aufbau

| Crate | Inhalt |
|---|---|
| `llmc-core` | `Fact` (Wert mit Sicherheitsgrad und Grund), Ereignisse, Anfragen, Pfade |
| `llmc-gguf` | GGUF-Kopf lesen, Quantisierung, KV-Cache pro Token |
| `llmc-hw` | GPU (Windows: DXGI + Leistungsindikatoren; Linux: nvidia-smi, sysfs), RAM, Speicherschätzung |
| `llmc-hub` | Hugging Face: Suche, Dateiliste, Kopf per Range, fortsetzbarer Download |
| `llmc-infer` | die eigene Inferenz-Engine: GGUF laden, Tokenizer, Chat-Vorlagen, Transformer, Sampling |
| `llmc-engine` | Backends `llmcraft` (eigene Engine), optional `llamacpp`, `ollama`, `lmstudio` hinter einem Trait, Herzschlag bei Stille |
| `llmc-store` | gespeicherte Chats in SQLite: Frage vor dem Senden, Antwort laufend fortgeschrieben, Unterbrochenes erkannt |
| `llmc-commands` | Befehlsregister: jede Aktion ist ein Befehl (typisiert und als JSON) |
| `llmc-web` | Web-Recherche: Suche über SearXNG, abgesicherter Seitenabruf mit IP-Prüfung |
| `llmc-mcp` | `llmcraft-mcp`, MCP-Server über stdio |
| `llmc-cli` | `llmcraft-cli` |
| `llmc-app` | `llmcraft`, die Desktop-App auf dem Craft-Framework |

## Grundsätze

- **Nichts erfinden.** Fehlt ein Wert, zeigt die Ausgabe `—` mit Begründung statt einer Null.
- **Abgelehnt statt still ignoriert.** Optionen, die ein Backend nicht umsetzen kann, führen zu einer Fehlermeldung mit Grund. Beispiel: LM Studio übernimmt die Kontextlänge nur beim Laden, nicht pro Anfrage.
- **Der Sendevorgang ist sichtbar.** Die Ausgabe zeigt Phasen (lädt Modell, liest Prompt, schreibt) und meldet bei Stille, dass noch gerechnet wird.
