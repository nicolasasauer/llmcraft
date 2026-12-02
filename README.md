# LLM Craft

Werkstatt für lokale Sprachmodelle: Modelle finden, prüfen, laden und ausführen, ohne dass etwas den Rechner verlässt. Das Konzept steht in [KONZEPT.md](KONZEPT.md).

Stand: **MVP 0.1, nur Kommandozeile** (`llmcraft-cli`). Die Desktop-Oberfläche folgt.

## Bauen

Rust 1.85 oder neuer:

```powershell
cargo build --release
.\target\release\llmcraft-cli.exe doctor
```

## Befehle

| Befehl | Was er tut |
|---|---|
| `doctor` | prüft Backends, GPU, Speicher, Modellordner und Hugging Face; nennt, was fehlt |
| `models` | alle Modelle aller Backends in einer Liste (`--backend` filtert) |
| `search <text>` | GGUF-Repos auf Hugging Face suchen |
| `files <besitzer/repo>` | alle GGUF-Dateien eines Repos mit Hardware-Check je Quantisierung |
| `info <ziel>` | Metadaten einer GGUF-Datei, auch auf Hugging Face ohne Download (HTTP-Range) |
| `fit <ziel> [--ctx N] [--kv f16\|q8_0\|q4_0]` | passt das Modell in den Grafikspeicher? |
| `pull <besitzer/repo> [--quant Q4_K_M]` | herunterladen, fortsetzbar, mit SHA-256-Prüfung |
| `run <modell> [-p "Frage"]` | chatten; ohne `-p` interaktiv |

`<ziel>` ist eine GGUF-Datei, ein lokales Modell (`llamacpp/name`) oder ein Hugging-Face-Repo. Jeder Befehl antwortet mit `--json` maschinenlesbar, `run --json` gibt ein Ereignis pro Zeile aus.

Bei `run` geht die Antwort nach stdout. Phasen, Denkschritte und Messwerte gehen nach stderr, damit sich die Antwort sauber weiterleiten lässt.

## Backends

| Backend | Modelle | Voraussetzung |
|---|---|---|
| `llamacpp` | eigene GGUF-Dateien und der LM-Studio-Modellordner (ohne Kopie) | `llama-server` aus [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) in `%LOCALAPPDATA%\llmcraft\bin`, im `PATH` oder per `LLMCRAFT_LLAMA_SERVER` |
| `ollama` | was Ollama installiert hat | laufendes Ollama (`OLLAMA_HOST`) |
| `lmstudio` | was LM Studio installiert hat | laufender LM-Studio-Server (`LMSTUDIO_URL`) |

Modellnamen tragen das Backend als Präfix (`ollama/qwen3:8b`). Ohne Präfix wird ein Name aufgelöst, solange er eindeutig ist.

llama.cpp läuft im MVP als Unterprozess (`llama-server`) und ist noch nicht eingebunden. Für das Einbinden fehlen auf dem Build-Rechner libclang und das Vulkan SDK. Hinter dem `Backend`-Trait lässt sich das später austauschen.

## Umgebungsvariablen

| Variable | Bedeutung |
|---|---|
| `LLMCRAFT_HOME` | Datenverzeichnis (Vorgabe: `%LOCALAPPDATA%\llmcraft`) |
| `LLMCRAFT_MODELS` | Modellordner (Vorgabe: `<home>\models`) |
| `LLMCRAFT_LLAMA_SERVER` | Pfad zu `llama-server` |
| `HF_TOKEN` | Token für geschützte Hugging-Face-Repos |
| `OLLAMA_HOST`, `LMSTUDIO_URL` | Adressen der Fremd-Backends |
| `NO_COLOR` | Farben abschalten |

## Aufbau

| Crate | Inhalt |
|---|---|
| `llmc-core` | `Fact` (Wert mit Sicherheitsgrad und Grund), Ereignisse, Anfragen, Pfade |
| `llmc-gguf` | GGUF-Kopf lesen, Quantisierung, KV-Cache pro Token |
| `llmc-hw` | GPU (Windows: DXGI + Leistungsindikatoren; Linux: nvidia-smi, sysfs), RAM, Speicherschätzung |
| `llmc-hub` | Hugging Face: Suche, Dateiliste, Kopf per Range, fortsetzbarer Download |
| `llmc-engine` | Backends `llamacpp`, `ollama`, `lmstudio` hinter einem Trait, Herzschlag bei Stille |
| `llmc-cli` | `llmcraft-cli` |

## Grundsätze

- **Nichts erfinden.** Fehlt ein Wert, zeigt die Ausgabe `—` mit Begründung statt einer Null.
- **Abgelehnt statt still ignoriert.** Optionen, die ein Backend nicht umsetzen kann, führen zu einer Fehlermeldung mit Grund. Beispiel: LM Studio übernimmt die Kontextlänge nur beim Laden, nicht pro Anfrage.
- **Der Sendevorgang ist sichtbar.** Die Ausgabe zeigt Phasen (lädt Modell, liest Prompt, schreibt) und meldet bei Stille, dass noch gerechnet wird.
