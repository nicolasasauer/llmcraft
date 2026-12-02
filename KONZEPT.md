# LLM Craft – Konzept

> Lokale Sprachmodelle laden, ausführen, vergleichen und als Werkzeug der ganzen Craft-Suite nutzen.
> Nativ, lokal, Open Source, steuerbar durch Agents.

Stand: 2. Dezember 2026 · Status: Entwurf

---

## 1. Idee in einem Satz

**LLM Craft** ist die Werkstatt der ArtCraft-Suite für lokale Sprachmodelle. Man findet ein passendes Modell für die eigene Hardware, chattet und experimentiert damit, misst Qualität und Tempo, verbindet es mit eigenen Dokumenten und Werkzeugen und stellt es allen anderen Crafts als lokale KI bereit. Nichts davon verlässt den Rechner.

## 2. Warum es in der Suite fehlt

Die Suite hat inzwischen 17 Crafting Apps (PhotoCraft, DeckCraft, WordCraft, GridCraft, CADCraft, SoundCraft, Craft Anything …) und mit **ArtCraft Studio** ein Programm für Bild- und Videogenerierung. Eine App für **lokale Sprachmodelle** gibt es nicht. Dabei passt sie besonders gut zu den Grundsätzen der Suite:

| Grundsatz der Suite | Was das für LLM Craft heißt |
|---|---|
| **Open Source** | Engine, UI und Formate liegen offen auf GitHub, mit freizügiger Lizenz wie bei den anderen Crafts. |
| **Native** (reines Rust, kein Electron) | Inferenz und UI in einem Prozess, ohne Python-Laufzeit oder Web-UI. Läuft auch als WASM im Browser (dort nur mit kleinen Modellen). |
| **Local** | Modelle, Chats, Dokumente und Embeddings bleiben auf der Platte. Es gibt keine Telemetrie und keine Cloud-Pflicht. |
| **Agent-ready** (CLI, JSON-Kanal, MCP) | LLM Craft ist selbst per MCP steuerbar und spricht als **MCP-Client** die anderen Crafts an. |

Der eigentliche Mehrwert: Heute steuert eine Cloud-KI die Crafts über MCP. Mit LLM Craft bekommt die Suite **ein eigenes lokales Gehirn**. Ein Modell auf dem eigenen Rechner kann dann DeckCraft, GridCraft oder WordCraft bedienen, ganz ohne Cloud.

## 3. Abgrenzung zu bestehenden Tools

| Tool | Stärke | Was LLM Craft anders macht |
|---|---|---|
| Ollama | einfacher Modell-Runner und API | volle Desktop-Werkstatt statt nur eines Daemons; Vergleich, Evaluierung, RAG |
| LM Studio | gute GUI | Open Source, nativ in Rust, per Agent steuerbar, in eine Suite eingebunden |
| Jan, GPT4All | Chat-Apps | Experimentier- und Messwerkzeuge statt nur eines Chats; Projektdateien |
| Open WebUI | Web-Frontend | kein Server und kein Docker nötig, eine einzige native App |
| llama.cpp | Engine | LLM Craft hat eine **eigene** Engine in Rust; llama.cpp bleibt als optionales Backend nutzbar |

Positionierung: **„Photoshop für lokale LLMs“**. Es geht nicht nur ums Chatten, sondern ums Bearbeiten, Vergleichen und Einbinden.

## 4. Zielgruppen

1. **Kreative und Wissensarbeiter in der Suite**: wollen in WordCraft umformulieren oder in GridCraft Formeln erklären lassen, ohne Daten in die Cloud zu geben.
2. **Tüftler und Entwickler**: probieren Modelle, Quantisierungen und Prompts aus und brauchen eine lokale OpenAI-kompatible API.
3. **Datenschutzsensible Nutzer** (Kanzleien, Praxen, Behörden, Firmen): brauchen RAG über interne Dokumente, komplett offline.
4. **Agent-Bauer**: wollen lokale Modelle mit MCP-Tools testen und mit Cloud-Modellen vergleichen.

## 5. Funktionsumfang

LLM Craft ist in **Arbeitsbereiche** gegliedert, ähnlich wie die Module in LightCraft oder die Bereiche in einer DAW.

### 5.1 Library: Modelle finden und verwalten
- Hugging Face durchsuchen (GGUF, Safetensors), gefiltert nach Lizenz, Größe, Sprache und Aufgabe (Chat, Code, Embedding, Vision).
- **Hardware-Check vor dem Download:** zeigt für jede Quantisierung (Q4_K_M, Q5_K_M, Q8_0 …), ob sie passt: ganz in VRAM, teilweise ausgelagert oder zu groß. Grundlage ist eine Speicherschätzung (siehe 7.4).
- Fortsetzbare Downloads mit Prüfsumme, Speicherort frei wählbar, schon vorhandene Ollama- und LM-Studio-Ordner lassen sich einbinden, ohne Dateien zu kopieren.
- Metadaten-Ansicht: Architektur, Kontextlänge, Chat-Template, Lizenz, Tokenizer.

### 5.2 Workbench: Chat und Playground
- Chat mit **verzweigten Verläufen**: an jeder Nachricht abzweigen, Varianten nebeneinander halten, wie Ebenen in PhotoCraft.
- **Inspector-Panel** für Sampling (Temperatur, top-p, min-p, Repeat Penalty, Seed), Kontextlänge, System-Prompt und Grammatik/JSON-Schema für strukturierte Ausgabe.
- Token-Ansicht: Tokenisierung sichtbar, auf Wunsch die Wahrscheinlichkeiten der Top-Kandidaten je Token (logprobs) als Heatmap.
- Live-Anzeige von Tokens/s, Time-to-First-Token, Kontextauslastung und VRAM.
- Multimodal, sobald das Modell es kann: Bilder in den Chat ziehen (z. B. Qwen-VL, Gemma).

### 5.3 Arena: Modelle vergleichen
- Ein Prompt geht an 2–4 Modelle oder Einstellungen gleichzeitig, die Antworten stehen nebeneinander.
- Blindbewertung (A/B) mit Ergebnisliste, die lokal gespeichert wird.
- Vergleich lokal gegen Cloud ist optional möglich, wenn der Nutzer einen eigenen API-Schlüssel hinterlegt. Standardmäßig ist das aus.

### 5.4 Bench: messen statt raten
- **Performance-Bench:** Prompt-Verarbeitung und Generierung in Tokens/s über verschiedene Kontextlängen, GPU-Layer und Quantisierungen, als Diagramm.
- **Eval-Sets:** eigene Testfälle (Prompt + erwartete Antwort bzw. Prüfregel: Regex, JSON-Schema, „enthält“, LLM-als-Richter). So kann man vor einem Modellwechsel prüfen, ob die eigenen Aufgaben noch funktionieren.

### 5.5 Knowledge: lokale Dokumente (RAG)
- Ordner oder Dateien hinzufügen (PDF, DOCX, Markdown, TXT, auch Dateien der anderen Crafts: `.deckcraft`, WordCraft-Dokumente, GridCraft-Tabellen).
- Lokales Embedding-Modell und eingebettete Vektordatenbank in einer Datei pro Wissenssammlung.
- Antworten mit **Quellenangabe**; ein Klick auf eine Quelle öffnet das Dokument in der passenden Craft-App.
- Ordner überwachen und bei Änderungen inkrementell neu indizieren.

### 5.6 Tools: Agent-Modus mit MCP
- LLM Craft ist **MCP-Client**: Jeder MCP-Server lässt sich verbinden, auch alle Crafts der Suite.
- **Freigabe-Workflow** wie in Craft Anything: Regeln, was ohne Nachfrage laufen darf (z. B. lesen ja, speichern oder löschen nur nach Bestätigung); alles andere landet als Anfrage zur Prüfung beim Nutzer.
- Tool-Aufrufe erscheinen als nachvollziehbare Schritte im Chatverlauf.
- Hinweis zur Eignung: Die App zeigt an, ob ein Modell zuverlässig Tools aufrufen kann (gemessen über ein eingebautes Eval-Set).

### 5.7 Serve: lokaler API-Server
- **OpenAI-kompatible** Endpunkte (`/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`) inklusive Tool-Calls und getrennt geliefertem `reasoning_content`, so funktionieren Aider, Continue, Codex CLI und Open WebUI sofort.
- **Nicht unterstützte Parameter werden abgelehnt** (`400` mit Begründung) statt still ignoriert, z. B. `n > 1`. Unbekannte Zusatzfelder werden dagegen toleriert, sonst brechen reale Clients.
- Standardmäßig nur `localhost`. Für das Heimnetz oder ein Tailnet gibt es einen expliziten Schalter mit Token-Schutz.
- Mehrere Modelle gleichzeitig geladen, mit Haltedauer pro Modell (`keep_alive`), Anheften (Pin), Vorwärmen und Warteschlange.

### 5.9 Remote: LLM Craft vom Telefon aus
- Der Rechner mit der GPU ist der Host, Telefon oder Laptop sind Fernbedienung, z. B. über Tailscale (`tailscale serve`, HTTPS). Das ist das Konzept von *local_ai_remote*, nur fest eingebaut.
- Client ist der **WASM-Build von LLM Craft** im Browser (oder eine schlanke Begleit-App): Chat, Modellverwaltung, Downloads, Live-Telemetrie.
- **Zwei getrennte Schlüssel mit getrennten Rechten:** ein *App-Token* (alles, inkl. Laden, Entladen, Downloads, Telemetrie) und ein *Agent-Token* (nur Modellliste und Chat). Ein Werkzeug soll einem kein Modell aus dem Speicher werfen, während man am Telefon damit arbeitet. Beide Tokens dürfen nicht gleich sein, damit sich der Agentenzugang einzeln widerrufen lässt. Ist die Agenten-Schnittstelle aus, antwortet sie mit `404`, nicht `401`.
- Lange Aufgaben (Downloads, Indizierung, Bench) laufen **im Host weiter**, auch wenn die Verbindung abreißt; der Client fragt nur den Stand ab.

### 5.8 Später: Forge (Feintuning)
- LoRA/QLoRA-Feintuning auf eigenen Datensätzen, Datensatz-Editor (JSONL) mit Vorschau, danach Zusammenführen und Quantisieren zu GGUF.
- Bewusst **nicht im MVP**: hoher Aufwand und hohe Hardware-Anforderungen.

## 6. Rolle in der Suite

```
                ┌───────────────────────────────┐
                │           LLM Craft           │
                │  Modelle · Chat · RAG · Bench │
                └───────┬───────────────┬───────┘
     MCP-Client (nutzt) │               │ MCP-Server / OpenAI-API (bietet)
       ┌────────────────┼───────┐       └────────────────┐
       ▼                ▼       ▼                        ▼
   DeckCraft       GridCraft  WordCraft ...     Craft Anything, WordCraft,
   (Folien bauen)  (Daten)    (Texte)           GridCraft, Fremd-Tools
                                                (nutzen lokale KI)
```

**Zwei Richtungen:**
1. **LLM Craft → Crafts:** Ein lokales Modell bedient die anderen Apps über deren MCP-Server. Beispiel: „Erstelle aus `quartal.grid` eine Präsentation mit drei Diagrammen“ läuft lokal über GridCraft und DeckCraft.
2. **Crafts → LLM Craft:** Die anderen Apps rufen die lokale KI für eingebaute Funktionen auf (Umformulieren in WordCraft, Formel-Erklärung in GridCraft, Alt-Texte in PhotoCraft, Sprechernotizen in DeckCraft). Dafür nutzen alle denselben Endpunkt; die Modellwahl erfolgt zentral in LLM Craft.

Optional teilt der **ArtCraft Launcher** jedem Craft mit, ob und wo LLM Craft läuft (Discovery).

## 7. Technisches Konzept

### 7.1 Architektur (Rust-Workspace)

```
llmcraft/
├─ crates/
│  ├─ llmc-core        Datenmodell: Projekt, Session, Verlauf (Baum), Presets
│  ├─ llmc-engine      Trait `InferenceBackend` + Scheduler, Warteschlange, KV-Cache-Verwaltung
│  ├─ llmc-infer       eigene Inferenz-Engine in reinem Rust (GGUF, Tokenizer, Transformer, Sampling)
│  ├─ llmc-hub         Hugging-Face-Suche, Downloads, Prüfsummen, Hardware-Fit
│  ├─ llmc-rag         Parser, Chunking, Embeddings, Vektorindex
│  ├─ llmc-mcp         `llmcraft-mcp`: MCP-Server (Steuerung über das Befehlsregister)
│  ├─ llmc-agent       Agent-Schleife mit MCP-Client: Tool-Aufrufe, Freigaben, Kontext-Budget (siehe 7.7)
│  ├─ llmc-server      OpenAI-kompatibler HTTP-Server
│  ├─ llmc-commands    Befehlsregister: jede Aktion ist ein Befehl (UI, CLI, JSON, MCP)
│  ├─ llmc-ui          native Oberfläche (gemeinsamer UI-Stack der Suite)
│  └─ llmc-cli         `llmcraft-cli` (headless)
└─ apps/
   ├─ desktop
   └─ web (WASM, kleine Modelle per WebGPU)
```

**Leitprinzip wie in DeckCraft:** *Jede Aktion ist ein Befehl.* UI, CLI, JSON-Kanal und MCP-Server greifen auf dasselbe Befehlsregister zu. Damit ist alles, was ein Mensch kann, auch per Agent möglich, und umgekehrt.

### 7.2 Backend-Abstraktion

```rust
pub trait InferenceBackend: Send + Sync {
    fn capabilities(&self) -> BackendCaps;              // GPU-Typen, Formate, Vision, Embeddings
    fn load(&self, spec: &ModelSpec, opts: &LoadOpts) -> Result<ModelHandle>;
    fn generate(&self, h: &ModelHandle, req: GenerateRequest)
        -> Result<TokenStream>;                          // Streaming inkl. logprobs
    fn embed(&self, h: &ModelHandle, texts: &[String]) -> Result<Vec<Vec<f32>>>;
    fn unload(&self, h: ModelHandle);
}
```

- **Haupt-Backend: die eigene Engine `llmc-infer`** (reines Rust, im Prozess). Sie lädt GGUF selbst, kann die gängigen Quantisierungen (Q2_K bis Q8_0, F16, BF16) und die verbreiteten dichten Architekturen (Llama, Mistral, Qwen 2/3, Phi-3, Gemma 1–3) und rechnet auf der CPU (AVX2/NEON). Damit ist LLM Craft nicht mehr auf llama.cpp, Ollama oder LM Studio angewiesen.
- **Als Nächstes:** GPU über wgpu-Compute-Shader (Vulkan, DirectX 12, Metal), passend zum UI-Stack der Suite, der wgpu ohnehin nutzt. Danach MoE, IQ-Quantisierungen und WASM/WebGPU.
- **Optional:** ein vorhandener `llama-server` als Backend, z. B. für GPU-Beschleunigung, solange die eigene Engine nur die CPU nutzt.
- **Fremd-Backends als Adapter:** Ein schon laufendes Ollama oder LM Studio lässt sich als Backend einbinden (wie im Gateway von *local_ai_remote*). So kann man umsteigen, ohne Modelle neu herunterzuladen, und beide Welten in der Arena vergleichen. Modellnamen tragen dann das Backend als Präfix (`ollama/qwen3:8b`, `llamacpp/qwen3-8b-q4`), weil die OpenAI-API nur einen flachen Namensraum kennt.
- Das Backend ist pro Modell austauschbar, so lassen sich Backends in der Arena direkt vergleichen.

### 7.3 Dateiformate

| Datei | Inhalt |
|---|---|
| `.llmcraft` | Projekt (ZIP-Container): Sessions als Baum, Presets, Eval-Sets, Verweise auf Modelle (per Hash, nicht eingebettet), Arena-Ergebnisse |
| `.llmpreset` | Teilbares Preset: Modell-Referenz, System-Prompt, Sampling, Tools, Grammatik |
| `.llmknow` | Wissenssammlung: Quellenliste, Chunks, Index (SQLite) |
| Import | Ollama-Modelfile, LM-Studio-Presets, OpenAI-Chatexporte, JSONL |
| Export | Markdown, JSONL (Feintuning-tauglich), PDF über PdfCraft |

Modelle selbst bleiben normale GGUF- und Safetensors-Dateien in einem gemeinsamen Modellordner, damit andere Tools sie weiter nutzen können.

### 7.4 Hardware-Check (Speicherschätzung)

```
Gewichte  ≈ Parameter × Bits pro Gewicht / 8
KV-Cache  = 2 × Layer × Kontextlänge × KV-Heads × Head-Dim × Bytes pro Wert
Gesamt    ≈ Gewichte + KV-Cache + Puffer (~10 %)
```

Beispiel Llama 3.1 8B, Q4_K_M, 8 192 Tokens Kontext (FP16-Cache):
Gewichte ≈ 4,9 GB; KV-Cache = 2 × 32 × 8 192 × 8 × 128 × 2 B = 1 GiB. Insgesamt also etwa 6,5 GB: passt in 8 GB VRAM.

Die App zeigt das als Ampel und schlägt vor, was hilft: kleinere Quantisierung, kürzerer Kontext, quantisierter KV-Cache (Q8) oder Auslagerung einzelner Layer auf die CPU.

### 7.5 Steuerung per CLI, JSON und MCP

```powershell
llmcraft-cli pull "bartowski/Qwen2.5-7B-Instruct-GGUF" --quant Q4_K_M
llmcraft-cli run qwen2.5-7b --prompt "Fasse zusammen:" --file bericht.pdf
llmcraft-cli bench qwen2.5-7b --ctx 2048,8192,32768
llmcraft-cli serve --port 11500
```

Auswahl der MCP-Tools des Servers:

| Tool | Zweck |
|---|---|
| `list_models`, `pull_model`, `load_model` | Modellverwaltung |
| `chat`, `complete`, `embed` | Inferenz |
| `run_eval`, `run_bench` | Messen |
| `knowledge_add`, `knowledge_query` | RAG |
| `list_commands`, `run_command`, `batch` | generischer Zugriff auf alle Befehle (wie in DeckCraft) |

So kann z. B. ein Cloud-Agent Routineaufgaben gezielt an ein lokales Modell abgeben. Das ist billiger, schneller und datensparsam.

### 7.6 Bewährte Muster aus *local_ai_remote*

Das Projekt *local_ai_remote* (Flutter-App + Python-Gateway für Ollama und LM Studio) hat mehrere Muster im Alltag erprobt, die LLM Craft direkt übernehmen sollte:

**1. Nichts erfinden: jeder unsichere Wert ist ein `Fact`.**
Werte, die fehlen können (VRAM, Kontextlänge, Quantisierung, Tokens/s, GPU-Temperatur …), reisen nicht als nackte Zahl, sondern als

```rust
pub struct Fact<T> {
    pub value: Option<T>,
    pub certainty: Certainty,   // Known | Unknown | Unsupported
    pub note: Option<String>,   // Begründung, wenn nicht Known
}
```

Die Oberfläche zeigt dann `—` mit aufklappbarem Grund statt einer `0`, die wie ein Messwert aussieht. Das gilt für die API, das MCP-Protokoll und die UI gleichermaßen.

**2. Die Datenbank ist die Wahrheit.**
Die Frage wird gespeichert, *bevor* die Anfrage rausgeht. Die Antwort wird während des Streams laufend fortgeschrieben (z. B. alle 300 ms). Beim Start werden hängengebliebene Antworten als `interrupted` markiert: Der halbe Text bleibt sichtbar, mit Knopf zum Neugenerieren. Ein Absturz kostet so nie einen Chat.

**3. Der Sendevorgang ist sichtbar.**
Statt eines Fortschrittsbalkens zeigt eine Phasenleiste, was gerade passiert: `queued → accepted → loading_model → processing_prompt → generating`. Dazu kommen Heartbeats bei Stille und ein Watchdog, damit man „rechnet noch“ von „hängt“ unterscheiden kann. Fehler kommen als eigenes Stream-Event mit Grund, nicht als abgerissene Verbindung. Der Stream trennt die Event-Typen `status`, `reasoning`, `delta`, `heartbeat`, `done` (mit Metriken) und `error`.

**4. Denkschritte sind getrennt.**
Reasoning wird angezeigt und gespeichert, gehört aber **nicht** in die Antwort und nicht in den nächsten Prompt. Ob ein Modell denkt, ist eine Fähigkeit des Modells (`thinking`), die man pro Chat ein- und ausschalten kann.

**5. Kontextverdichtung ist optional und umkehrbar.**
Ab etwa 75 % Füllstand fasst LLM Craft ältere Nachrichten zusammen; die letzten Nachrichten bleiben wörtlich. Die Originale werden nie gelöscht, sondern nur aus dem Kontext genommen. Die Verdichtung läuft *nach* einer Antwort, nicht vor dem Senden, damit man nicht doppelt wartet. Die Kontextleiste zeigt den Füllstand.

**6. Telemetrie mit Blick auf den stillen Überlauf.**
Wenn der VRAM nicht reicht, legt der Treiber den Rest oft still im System-RAM ab („Gemeinsamer GPU-Speicher“). Der VRAM sieht dann unauffällig aus, das Modell ist aber um ein Vielfaches langsamer. LLM Craft zeigt deshalb pro geladenem Modell den **Anteil auf der GPU** (`vram_fraction`) und den **geteilten Speicher** und warnt, sobald er nennenswert wird. Die GPU mit dem meisten eigenen VRAM gilt als Inferenz-GPU, nicht die erste in der Liste (unter Windows oft die integrierte Grafik). GPU-Quellen werden der Reihe nach probiert (Windows-Leistungsindikatoren/DXGI, `nvidia-smi`, `rocm-smi`, `amdgpu_top`), die erste funktionierende wird gemerkt.

**7. Hardware-Check mit ehrlicher Ampel.**
Die Schätzung aus 7.4 nutzt `kv_bytes_per_token` aus den Modell-Metadaten und den *freien* VRAM aus der Telemetrie. Ergebnis: „passt“, „knapp“, „ein Teil läuft auf der CPU“ oder **„nicht abschätzbar“ mit Grund**, wenn eine Angabe fehlt. Bei Sliding-Window-Modellen ist der Wert als Obergrenze gekennzeichnet.

**8. Web-Recherche als Werkzeug, aber abgesichert.**
Websuche über eine lokale Suchquelle (z. B. SearXNG) und Seitenabruf als eingebautes Tool, standardmäßig aus. Das Modell *schlägt* jeden Aufruf vor, der Nutzer bestätigt einzeln. Der Seitenabruf prüft die **aufgelöste IP** statt des Namens, verbindet genau mit dieser IP (Schutz vor DNS-Rebinding), verfolgt Umleitungen selbst, sperrt Loopback, private Netze, Link-Local, Cloud-Metadaten sowie `100.64.0.0/10` (Tailscale) und liest höchstens eine feste Datenmenge (z. B. 2 MB). Der Werkzeugkatalog gehört dem Host: Ein Client kann keine eigenen Tools definieren, die der Host dann ausführt.

**9. Eingaben streng prüfen.**
Modellnamen werden gegen ein Muster geprüft (z. B. `^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$`), damit ein Name wie `--all` nicht als Schalter an eine CLI geht. Ladeoptionen sind eine feste Liste (`context_length`, `keep_alive`, `gpu: auto|max|off`) mit Obergrenzen, keine durchgereichten Backend-Optionen.

**10. Diagnose statt Rätselraten.**
`llmcraft-cli doctor` (und eine Ansicht in der App) prüft der Reihe nach, was fehlt, und nennt es beim Namen, wie `start.ps1` in *local_ai_remote*:

```
Backends
  [ok]   llama.cpp (Vulkan) geladen
  [!]    LM Studio laeuft nicht – GUI starten oder: lms server start
GPU
  [ok]   Radeon RX 7900 XTX, 24 GiB, Quelle: Leistungsindikatoren
Recherche
  [ok]   SearXNG auf http://127.0.0.1:8888
```

Ein fehlendes Backend ist kein Abbruchgrund; der Rest funktioniert weiter.

### 7.7 Agenten: schlanke Schleife innen, Orchestrierung außen

**Entscheidung:** LLM Craft bekommt kein eigenes Agent-Framework. Es bekommt eine **schlanke Agent-Schleife** als eigene Crate (`llmc-agent`). Dort liegt auch der MCP-Client, mit dem LLM Craft die Crafts anspricht; `llmc-mcp` bleibt der MCP-Server `llmcraft-mcp`, über den andere LLM Craft steuern. Orchestrierung über mehrere Apps, lange Workflows und mehrere Agenten bleiben **außerhalb** von LLM Craft.

**Innen, in `llmc-agent`**, ohne Abhängigkeit zur Oberfläche, damit App, CLI (`run --tools`), Befehlsregister und `serve` denselben Code nutzen:

- **Tool-Aufrufe erzwingen:** Kleine Modelle rufen Tools unzuverlässig auf. Mit der eigenen Engine legt LLM Craft den Tool-Aufruf selbst fest: Der Sampler in `llmc-infer` lässt beim Erzeugen nur Tokens zu, die zum JSON-Schema des Tools passen. Das gilt für jedes Modell, das die Engine rechnen kann. Ein externer `llama-server` kann das über seine Grammatik-Option ebenfalls. Kann ein Backend es nicht (Ollama, LM Studio), wird die Option mit Grund abgelehnt, nicht still ignoriert.
- **Kontext-Budget:** Tool-Beschreibungen kosten Kontext. Die Schleife kennt Kontextlänge und VRAM (7.4) und kürzt die Tool-Liste oder warnt vor dem Start, wenn sie nicht passt.
- **Freigaben:** Die Regeln aus 5.6 (lesen ohne Nachfrage, schreiben und löschen nur nach Bestätigung) gelten hier, für UI, CLI und MCP gleich.
- **Sichtbare Schritte:** Das `Event`-Enum in `llmc-core` bekommt `ToolCall`, `ToolResult` und `ApprovalNeeded`. Tool-Schritte erscheinen damit in der Phasenleiste und in `run --json` wie alle anderen Ereignisse.
- **Eignung messen:** Das Eval-Set „kann zuverlässig Tools aufrufen“ (5.6, 5.4) läuft über dieselbe Schleife.
- Ein Agent-Lauf ist ein **Befehl** im Befehlsregister und damit auch per MCP erreichbar.

**Außen:** Craft Anything, Claude Code, Aider, Codex CLI und andere Agenten nutzen LLM Craft als lokales Modell. Dafür braucht es von LLM Craft nur zwei Dinge: den OpenAI-kompatiblen Endpunkt **mit Tool-Calls** (5.7) und den MCP-Server (7.5). Den MCP-Server gibt es schon (`llmcraft-mcp`), ebenso `llmcraft-cli serve`. `serve` lehnt `tools` aber noch mit `400` ab, das ist die eigentliche Lücke. Ein zweites Orchestrierungs-Framework in LLM Craft würde Craft Anything doppelt bauen.

**Keine fremden Agent-Frameworks als Abhängigkeit.** Die Schleife ist klein. Ein fremdes Framework würde genau das verdecken, was LLM Craft sichtbar machen will: Phasen, `Fact`-Werte und Ablehnungen mit Grund.

**Reihenfolge:**

1. Tool-Typen in `llmc-core` (Tools in `ChatRequest`, neue Events). Zuerst die eigene Engine (`llmcraft`): Tool-Definitionen über das Chat-Template ins Prompt bringen und Tool-Aufrufe aus der Ausgabe lesen. Danach die Adapter `llamacpp`, `ollama` und `lmstudio` für Tool-Calls im OpenAI-Format.
2. `serve` nimmt `tools` an, statt sie abzulehnen. Ab hier können externe Agenten LLM Craft als lokales Modell mit Tools nutzen.
3. Schema-geführtes Sampling in `llmc-infer`.
4. `llmc-agent` mit Schleife, MCP-Client für die Crafts und Freigaberegeln, als Befehl im Befehlsregister und damit auch über `llmcraft-mcp` erreichbar.

## 8. Oberfläche

```
┌────────────────────────────────────────────────────────────────────────────┐
│ LLM Craft   Library  Workbench  Arena  Bench  Knowledge  Tools  Serve   ⚙   │
├──────────────┬────────────────────────────────────────────┬────────────────┤
│ SESSIONS     │  qwen2.5-7b · Q4_K_M · 8k ctx     ● 42 t/s │ INSPECTOR      │
│ ▸ Recherche  │                                            │ Modell  [▾]    │
│ ▾ Angebot    │  Du: Formuliere das Angebot freundlicher…  │ Temp    0.7 ━● │
│   ├ Var. A   │                                            │ top-p   0.9 ━● │
│   └ Var. B ◀ │  KI: Gern! Hier ist eine Version …         │ min-p   0.05   │
│              │      ⟲ neu  ⑂ abzweigen  ⇄ vergleichen     │ Kontext 8192   │
│ WISSEN       │                                            │ System-Prompt  │
│ ☑ Firmen-PDF │                                            │ [ … ]          │
│              │                                            │ Tools          │
│ TOOLS        │                                            │ ☑ DeckCraft    │
│ ☑ GridCraft  ├────────────────────────────────────────────┤ ☐ Dateisystem  │
│              │  [ Nachricht …                         ] ⏎ │ VRAM ▓▓▓▓▓░ 6/8│
└──────────────┴────────────────────────────────────────────┴────────────────┘
```

Aufbau wie in den anderen Crafts: links Struktur (Sessions, Wissen, Tools), in der Mitte die Arbeitsfläche, rechts der Inspector mit Eigenschaften.

## 9. Datenschutz und Sicherheit

- Standardmäßig **offline**. Netzwerkzugriff nur für Modell-Downloads und nur auf Anfrage.
- Keine Telemetrie. Absturzberichte nur lokal und nur mit Zustimmung versendbar.
- Tool-Aufrufe laufen über Freigaberegeln; Schreib- und Löschaktionen brauchen standardmäßig eine Bestätigung.
- Der API-Server lauscht nur auf `localhost`, sofern er nicht ausdrücklich freigegeben wird.
- Modelle werden per Hash geprüft. Formate, die Code ausführen können (Pickle), werden nicht geladen; nur GGUF und Safetensors.
- Lizenz des Modells ist überall sichtbar (z. B. Hinweis bei nicht-kommerziellen Lizenzen).

## 10. Roadmap

| Phase | Inhalt | Ergebnis |
|---|---|---|
| **0.1 – MVP** | Library (GGUF-Suche, Download, Hardware-Check), Workbench (Chat, Inspector, Streaming mit Phasen), llama.cpp-Backend, Ollama/LM-Studio-Adapter, `Fact`-Datenmodell, Telemetrie, `llmcraft-cli` inkl. `doctor`, OpenAI-kompatibler Server | ersetzt Ollama/LM Studio für den Alltag |
| **0.2 – Agent-ready** | Befehlsregister komplett, MCP-Server, MCP-Client mit Freigabe-Workflow, Anbindung an DeckCraft und GridCraft, Web-Recherche-Tool | lokales Modell steuert Crafts |
| **0.25 – Remote** | Fernzugriff über Tailnet, App- und Agent-Token, WASM-Client als Fernbedienung | GPU-Rechner vom Telefon aus nutzen |
| **0.3 – Knowledge** | RAG mit Quellenangaben, Ordner-Überwachung, Craft-Dateiformate | Offline-Assistent für eigene Dokumente |
| **0.4 – Messen** | Arena, Bench, Eval-Sets | Modellwahl wird nachvollziehbar |
| **0.5 – Web** | candle/WebGPU-Backend, WASM-Build | LLM Craft im Browser-Tab |
| **1.0** | Stabilität, Installer für alle Plattformen, Doku im craft.wiki | stabile Version |
| **danach** | Forge (LoRA-Feintuning), Spracheingabe/-ausgabe (Brücke zu SoundCraft), Multi-GPU | |

## 11. Risiken und offene Fragen

- **Abhängigkeit von llama.cpp (C++):** gelöst. Die eigene Engine `llmc-infer` ist reines Rust; llama.cpp, Ollama und LM Studio sind nur noch optionale Backends. Offen ist die GPU-Beschleunigung in der eigenen Engine (geplant über wgpu).
- **GPU-Vielfalt:** CUDA, ROCm, Vulkan, Metal bedeuten viele Build-Varianten. Der Launcher könnte automatisch den passenden Build wählen.
- **Tool-Calling kleiner Modelle** ist oft unzuverlässig. Gegenmittel: Grammatik-geführte Ausgabe, Eval-Anzeige pro Modell, einfache Tool-Schemata.
- **Modell-Lizenzen** sind uneinheitlich (Llama, Gemma, Apache, MIT). Die Lizenzanzeige ist Pflicht, eine Rechtsprüfung wird nicht ersetzt.
- **Name:** „LLM Craft“ ist eindeutig, passt aber sprachlich weniger zu PhotoCraft oder WordCraft. Alternativen: *ModelCraft*, *ThinkCraft*, *ChatCraft*.
- **Offen:** Welcher UI-Stack wird in der Suite genutzt, und gibt es gemeinsame Crates (Befehlsregister, MCP-Server, Theme), die LLM Craft übernehmen kann? Das sollte man vor dem Start in den Repos von `storytold` prüfen.

## 12. Nächste Schritte

1. Gemeinsame Crates und den UI-Stack der Suite in den `storytold`-Repos sichten (z. B. DeckCraft). Parallel den API-Vertrag von *local_ai_remote* (`API_CONTRACT.md`, `AGENTS.md`) als Ausgangspunkt für die LLM-Craft-API nehmen.
2. Prototyp: `llmcraft-cli` mit llama.cpp-Backend, Hugging-Face-Download und Hardware-Check.
3. Befehlsregister und MCP-Server nach dem Muster von DeckCraft.
4. Erste Desktop-Oberfläche: Library und Workbench.
5. Konzept den ArtCraft-Entwicklern vorstellen (Discord), ob LLM Craft als offizielle Craft oder als Community-Projekt starten soll.
