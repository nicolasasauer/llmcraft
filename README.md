# LLM Craft

Werkstatt für lokale Sprachmodelle: Modelle finden, prüfen, laden und ausführen, ohne dass etwas den Rechner verlässt. Das Konzept steht in [KONZEPT.md](KONZEPT.md).

Stand: **MVP 0.1** mit Kommandozeile (`llmcraft-cli`) und erster Desktop-App (`llmcraft`).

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

- **Bibliothek:** Modelle aller Backends, Suche auf Hugging Face, Dateien eines Repos mit Hardware-Ampel je Quantisierung und Kontextlänge, Download mit Fortschritt.
- **Chat:** Verlauf, Phasen des Sendevorgangs, Denkschritte (live, danach eingeklappt), Messwerte; rechts Einstellungen für System-Prompt, Temperatur, Kontext, GPU und Denkschritte.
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
| `doctor` | prüft Backends, GPU, Speicher, Modellordner und Hugging Face; nennt, was fehlt |
| `models` | alle Modelle aller Backends in einer Liste (`--backend` filtert) |
| `search <text>` | GGUF-Repos auf Hugging Face suchen |
| `files <besitzer/repo>` | alle GGUF-Dateien eines Repos mit Hardware-Check je Quantisierung |
| `info <ziel>` | Metadaten einer GGUF-Datei, auch auf Hugging Face ohne Download (HTTP-Range) |
| `fit <ziel> [--ctx N] [--kv f16\|q8_0\|q4_0]` | passt das Modell in den Grafikspeicher? |
| `pull <besitzer/repo> [--quant Q4_K_M]` | herunterladen, fortsetzbar, mit SHA-256-Prüfung |
| `run <modell> [-p "Frage"]` | chatten; ohne `-p` interaktiv |
| `ui` | startet die Desktop-App |
| `install-shortcut` | Verknüpfungen für die Desktop-App anlegen oder entfernen |

`<ziel>` ist eine GGUF-Datei, ein lokales Modell (`llamacpp/name`) oder ein Hugging-Face-Repo. Jeder Befehl antwortet mit `--json` maschinenlesbar, `run --json` gibt ein Ereignis pro Zeile aus.

Bei `run` geht die Antwort nach stdout. Phasen, Denkschritte und Messwerte gehen nach stderr, damit sich die Antwort sauber weiterleiten lässt.

## MCP-Server

`llmcraft-mcp` macht LLM Craft für Agents steuerbar, in derselben Form wie die anderen Crafts der ArtCraft-Suite (Protokoll über `craft-mcp-server` aus den craft-libs). Er spricht MCP über stdio:

| Werkzeug | Zweck |
|---|---|
| `list_commands` | alle Befehle mit Parameter-Schema und Wirkung (`read`, `network`, `load`, `files`) |
| `run_command` | einen Befehl ausführen |
| `batch` | mehrere Befehle nacheinander, Halt beim ersten Fehler |
| `chat` | ein lokales Modell antworten lassen (Kurzform für `chat.send`) |

Befehle bisher: `app.links`, `app.doctor`, `models.list`, `hub.search`, `chat.send`. Sie liegen im Crate `llmc-commands` und lassen sich auch direkt aus Rust aufrufen (typisierte Funktionen wie `llmc_commands::chat`).

Einbinden, z. B. in Claude Code:

```powershell
claude mcp add llmcraft -- C:\Pfad\zu\llmcraft-mcp.exe
```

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
| `llmc-commands` | Befehlsregister: jede Aktion ist ein Befehl (typisiert und als JSON) |
| `llmc-mcp` | `llmcraft-mcp`, MCP-Server über stdio |
| `llmc-cli` | `llmcraft-cli` |
| `llmc-app` | `llmcraft`, die Desktop-App auf dem Craft-Framework |

## Grundsätze

- **Nichts erfinden.** Fehlt ein Wert, zeigt die Ausgabe `—` mit Begründung statt einer Null.
- **Abgelehnt statt still ignoriert.** Optionen, die ein Backend nicht umsetzen kann, führen zu einer Fehlermeldung mit Grund. Beispiel: LM Studio übernimmt die Kontextlänge nur beim Laden, nicht pro Anfrage.
- **Der Sendevorgang ist sichtbar.** Die Ausgabe zeigt Phasen (lädt Modell, liest Prompt, schreibt) und meldet bei Stille, dass noch gerechnet wird.
