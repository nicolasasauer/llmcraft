<p align="center">
  <img src="assets/app-icon/hicolor/256x256/apps/llmcraft.png" width="128" height="128" alt="LLM-Craft-Icon: ein gestochener Papagei auf einer petrolfarbenen Kachel">
</p>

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

`llmcraft` ist auf dem Craft-Framework gebaut wie DeckCraft und die übrigen Crafts (egui, `ShellApp`, `AppShell`). Links eine Seitenleiste mit den vier Bereichen und der Auslastung von Grafik- und Arbeitsspeicher, unten eine Statusleiste mit den Backends und dem laufenden Download. Hell- und Dunkelmodus folgen dem System; der Akzent ist das Petrol des Icons.

![Chat](docs/images/chat.png)

- **Chat:** Modellwahl oben, Verlauf als Unterhaltung mit einfachem Markdown (Listen, Fettdruck, Codeblöcke mit Kopierknopf), Denkschritte live und danach eingeklappt, Messwerte unter jeder Antwort. Ohne Modell zeigt der Chat die vorhandenen Modelle zum Anklicken, ein neuer Chat Vorschläge zum Einstieg. Enter sendet, Shift+Enter bricht die Zeile um. Rechts lassen sich die gespeicherten Chats und die Einstellungen einblenden: System-Prompt, Antwortstil (Präzise, Ausgewogen, Kreativ oder eigene Temperatur), Denkschritte, Kontext und GPU. Chats und Einstellungen bleiben über Neustarts erhalten; eine unterbrochene Antwort ist als solche markiert und lässt sich erneut anfordern.
- **Ressourcenbedarf vor dem Laden:** In den Einstellungen des Chats steht, was das gewählte Modell mit den gewählten Einstellungen braucht (Gewichte, Speicher für den Kontext, Puffer) und ob es auf der Grafikkarte oder der CPU rechnet; die Ampel dazu steht auch oben neben dem Modell. „Für diesen Rechner optimieren“ wählt die Einstellungen, die die Hardware am besten nutzen: dieselbe Datei über `llama-server`, wenn das die Grafikkarte nutzt, alles auf die GPU, wenn es passt, und den längsten Kontext, der noch passt. Jede Einstellung ist unter dem Feld erklärt.
- **Bibliothek:** alle Modelle aller Backends als Karten mit Größe, Quantisierung, Kontext und Fähigkeiten; Filter nach Name und Backend.
- **Entdecken:** vier handverlesene Modelle für den Einstieg, eines davon für diesen Rechner empfohlen und mit einem Klick zu laden; dazu die Suche auf Hugging Face mit beliebten Vorschlägen, Dateien eines Repos mit Hardware-Ampel je Quantisierung und Kontextlänge. Die größte Variante, die in den Grafikspeicher passt, ist als „Empfohlen“ markiert. Downloads mit Fortschritt; ein fertiges Modell öffnet sich mit einem Klick im Chat.
- **Verbinden:** den API-Server ein- und ausschalten und die fertige Zeile kopieren, mit der ein KI-Agent (MCP) angebunden wird.
- **System:** Backends mit Hinweisen, was fehlt, GPUs, Arbeitsspeicher und Ordner, wie `doctor`; dazu Modellordner, Hugging-Face-Token (Schlüsselbund) und Sprache.

| Bibliothek | Entdecken | Dunkelmodus |
|---|---|---|
| ![Bibliothek](docs/images/bibliothek.png) | ![Dateien eines Repos](docs/images/entdecken-dateien.png) | ![Chat im Dunkelmodus](docs/images/chat-dunkel.png) |

Das Icon, ein gestochener Papagei im Stil der Crafting Apps, und seine Dateien sind in [assets/app-icon](assets/app-icon/README.md) beschrieben.

Für Screenshots und Arbeit an der Oberfläche ohne laufende Backends füllt `LLMCRAFT_DEMO=1` die App mit Beispieldaten; `LLMCRAFT_DEMO_VIEW` (`chat`, `settings`, `start`, `welcome`, `library`, `discover`, `repo`, `system`) wählt die Ansicht, `LLMCRAFT_DEMO_MODE=dark` den Dunkelmodus.

Starten:

```powershell
llmcraft-cli ui
```

Verknüpfung auf dem Desktop und im Startmenü (unter Linux ein `.desktop`-Eintrag):

```powershell
llmcraft-cli install-shortcut
```

`--no-desktop`, `--no-start-menu` und `--remove` steuern, was angelegt oder entfernt wird. Die Verknüpfung zeigt auf die `llmcraft.exe` neben der CLI, also am besten einen Release-Build nehmen. Unter Linux legt der Befehl auch das Icon im hicolor-Thema ab.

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
| `starters` | handverlesene Modelle für den Einstieg, bewertet für diesen Rechner |
| `plan <modell> [--ctx N] [--gpu auto\|max\|off]` | was das Modell mit diesen Einstellungen braucht und wo es rechnet, vor dem Laden |
| `optimize <modell>` | die Einstellungen, die diesen Rechner am besten nutzen |
| `run <modell> [-p "Frage"]` | chatten; ohne `-p` interaktiv |
| `chats [list\|show <id>\|delete <id>]` | gespeicherte Chats; `run --chat new` beginnt einen, `run --chat <id>` setzt ihn fort |
| `settings [show\|set …]` | Einstellungen zeigen und ändern |
| `token [status\|set\|clear]` | Hugging-Face-Token im Schlüsselbund des Systems |
| `serve [--port 11500]` | OpenAI-kompatibler API-Server für andere Crafts und Werkzeuge |
| `mcp --automation-read-root <ordner> --automation-write-root <ordner>` | MCP-Server für Agents |
| `commands`, `call <befehl>` | das Befehlsregister auflisten; einen Befehl mit JSON-Parametern ausführen |
| `ui` | startet die Desktop-App |
| `install-shortcut` | Verknüpfungen für die Desktop-App anlegen oder entfernen |

`<ziel>` ist eine GGUF-Datei, ein lokales Modell (`llmcraft/name`) oder ein Hugging-Face-Repo. Jeder Befehl antwortet mit `--json` maschinenlesbar, `run --json` gibt ein Ereignis pro Zeile aus.

Bei `run` geht die Antwort nach stdout. Phasen, Denkschritte und Messwerte gehen nach stderr, damit sich die Antwort sauber weiterleiten lässt.

## Eigene Inferenz-Engine

Die Crate `llmc-infer` ist in reinem Rust geschrieben und läuft im selben Prozess wie App oder CLI. Fremde Programme, C++ oder einen Hintergrund-Dienst braucht sie nicht.

- **GGUF direkt:** speicherabgebildet geladen (auch geteilte Dateien), ohne Kopie und ohne Umwandlung.
- **Quantisierungen:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, also alle gängigen Dateien von Q2_K bis Q8_0. IQ-Formate fehlen noch.
- **Architekturen:** Llama (auch Mistral, SmolLM 1/2 …), Qwen 2/2.5/3, Phi-3, Gemma 1/2/3. Mixture-of-Experts noch nicht.
- **Prüfung beim Laden:** Jede Tensorform wird gegen die Metadaten geprüft. Eine defekte oder unpassende Datei scheitert mit einer Meldung, nicht mitten in der Rechnung. Stürzt eine Rechnung doch ab, wird das Modell entladen und die nächste Anfrage lädt es frisch.
- **Tokenizer:** Byte-BPE (Qwen, Llama 3, SmolLM, Mistral Nemo/Tekken, GPT-2) und SentencePiece (Llama 2, Mistral, Gemma, Phi-3) aus den GGUF-Metadaten. Nutzertext kann keine Steuertokens einschleusen. Kennt die Engine die Vorzerlegung eines Modells nicht, sagt sie das beim Laden, statt stillschweigend abzuweichen.
- **Chat-Vorlagen:** ChatML, Llama 3, Gemma, Phi-3/4, Mistral (drei Varianten), Llama 2, DeepSeek R1, Granite. Erkannt wird an der Vorlage in der Datei, der Prompt wird selbst gebaut.
- **Denkschritte:** `<think>…</think>` wird getrennt gestreamt. Bei Qwen 3 lässt sich das Denken abschalten.
- **Sampling:** Temperatur, top-k, top-p, min-p, Wiederholungsstrafe, Seed, Stopptexte.
- **KV-Cache-Wiederverwendung:** Bei Folgefragen wird nur der neue Teil des Verlaufs gerechnet.
- **Abbrechen:** Hört niemand mehr zu (Client getrennt, App geschlossen), endet die Rechnung, auch schon während des Prompts.
- **Rechnen:** auf der CPU, parallel über die physischen Kerne (auf Apple Silicon die Leistungskerne), mit handgeschriebenen Kernen für AVX2 (x86-64) und NEON (ARM64). Ein SIMD-Kern wird nur genutzt, wenn er beim Start denselben Wert liefert wie der einfache Code; sonst rechnet die Engine portabel weiter. Gewichte bleiben quantisiert, die Aktivierungen werden blockweise auf int8 gebracht.

Geprüft gegen llama.cpp: Der Tokenizer liefert bei allen Testdaten von llama.cpp dasselbe Ergebnis (Qwen 2, Qwen 3.5, Llama 3, Llama 2, Phi-3, GPT-2, dazu SmolLM und Tekken mit eigenen Grenzfällen). Die Logits stimmen für alle sieben Architekturen überein, und bei allen Quantisierungen liegt die Engine gegenüber den exakt entpackten Gewichten mindestens so nah wie llama.cpp.

Diese Vergleiche laufen als Tests mit (`cargo test -p llmc-infer`): Winzige Modelle aller Architekturen werden im Test erzeugt und gegen Referenz-Logits aus llama.cpp gerechnet, jeder Quantisierungstyp gegen Zeilen, die llama.cpp quantisiert und gguf-py entpackt hat. Die Referenzdaten liegen unter `crates/llmc-infer/tests/data` und lassen sich mit `tests/tools/make_reference.py` erneuern. Werkzeuge für echte Modelle (Logits vergleichen, Tempo messen) liegen unter `crates/llmc-infer/examples/`. Die CI baut und testet auf Linux (x86-64 und ARM64), macOS (Apple Silicon) und Windows.

**Tempo:** Die Engine ist auf Korrektheit und Übertragbarkeit gebaut, nicht auf Höchsttempo. llama.cpp ist auf derselben CPU derzeit um ein Mehrfaches schneller (gemessen auf einem AVX-512-Rechner mit einem kleinen Testmodell: etwa 4- bis 8-mal). Wer das Tempo braucht, nimmt bis auf Weiteres `llama-server` als optionales Backend. `cargo run -p llmc-infer --release --example bench -- modell.gguf` misst es auf dem eigenen Rechner.

Noch nicht dabei: Rechnen auf der GPU. Bis dahin kann ein vorhandener `llama-server` als optionales Backend die GPU übernehmen.

## MCP-Server

`llmcraft-cli mcp` macht LLM Craft für Agents steuerbar, in derselben Form wie die anderen Crafts der ArtCraft-Suite (Protokoll über `craft-mcp-server` aus den craft-libs). Er spricht MCP über stdio und startet nur mit Roots: Ordnern, aus denen ein Agent lesen und in die er schreiben darf. Jeder Pfad eines Befehls wird dagegen geprüft; ein Pfad außerhalb wird mit `denied` abgelehnt.

```powershell
claude mcp add llmcraft -- C:\Pfad\zu\llmcraft-cli.exe mcp --automation-read-root C:\Modelle --automation-write-root C:\Modelle
```

Der Modellordner muss in einer Schreib-Root liegen, damit ein Agent Modelle laden kann; der Chat-Ordner, damit er Chats speichern kann.

| Werkzeug | Zweck |
|---|---|
| `list_commands` | alle Befehle mit Parameter-Schema und Wirkung (`read`, `network`, `load`, `files`) |
| `run_command` | einen Befehl ausführen |
| `batch` | mehrere Befehle nacheinander, Halt beim ersten Fehler |
| `chat` | ein lokales Modell antworten lassen (Kurzform für `chat.send`) |

## Befehlsregister

Jede Aktion ist ein Befehl im Crate `llmc-commands`. Kommandozeile, Desktop-App und MCP-Server rufen dieselben Befehle auf; aus Rust gibt es sie als typisierte Funktionen (`llmc_commands::chat`).

| Befehl | Wirkung | Zweck |
|---|---|---|
| `app.links`, `app.doctor` | read, network | Links; Diagnose von Backends, Hardware, Ordnern und Hugging Face |
| `settings.get`, `settings.set` | read, files | Einstellungen lesen und ändern |
| `models.list` | read | Modelle aller Backends |
| `model.info`, `model.fit` | network | Metadaten einer GGUF-Datei; passt sie in den Speicher? |
| `model.plan`, `model.optimize` | read | Ressourcenbedarf eines Modells mit gegebenen Einstellungen; die besten Einstellungen für diesen Rechner |
| `hub.starters` | read | Modelle für den Einstieg, eines empfohlen |
| `hub.search`, `hub.files`, `hub.pull` | network, files | suchen, Dateien eines Repos mit Hardware-Check, herunterladen |
| `hub.token.status`, `hub.token.clear` | read, files | Hugging-Face-Token: woher es kommt; aus dem Schlüsselbund entfernen |
| `chat.send` | load | Antwort eines Modells, auf Wunsch in einen gespeicherten Chat |
| `chats.list`, `chats.get`, `chats.delete` | read, files | gespeicherte Chats |

`llmcraft-cli commands` listet sie, `llmcraft-cli call <befehl> --args '{…}'` führt einen aus und gibt sein JSON-Ergebnis zurück. Titel, Beschreibungen und Fehler der Befehle sind englisch, weil Agents sie lesen.

## Was wo gespeichert wird

LLM Craft folgt der Speicherregel der Craft-Suite:

| Was | Wo |
|---|---|
| Modelle | der gemeinsame Modellordner der Suite, `%LOCALAPPDATA%\ArtCraft\models` (Linux: `$XDG_DATA_HOME/ArtCraft/models`); änderbar in der App unter System oder mit `llmcraft-cli settings set --models-dir` |
| Einstellungen | `config.toml` im Konfigurationsordner (`%APPDATA%\llmcraft`, `~/.config/llmcraft`), über `craft-settings`: atomar gespeichert, mit Sicherung |
| Chats | eine JSON-Datei je Chat in `%LOCALAPPDATA%\llmcraft\chats` |
| Hugging-Face-Token | Schlüsselbund des Systems (`llmcraft-cli token set`), oder die Umgebungsvariable `HF_TOKEN` |

Der frühere Modellordner `%LOCALAPPDATA%\llmcraft\models` wird weiter mitgelesen; dort liegende Modelle bleiben nutzbar, neue Downloads gehen in den Ordner der Suite.

Ein Chat wird gespeichert, bevor das Modell rechnet, und laufend fortgeschrieben. Bricht die App ab, bleibt die halbe Antwort erhalten und ist als unterbrochen markiert; sie geht nicht wieder an das Modell.

## Sprache

Die Texte von App und Kommandozeile stehen englisch im Code und werden über `craft-i18n` übersetzt (Crate `llmc-l10n`). Der deutsche Katalog liegt im Repo unter `crates/llmc-l10n/locales/de/llmcraft.tsv`. Die Sprache folgt dem System und lässt sich unter System oder mit `llmcraft-cli settings set --language de` festlegen. Meldungen aus den unteren Crates (Engine, Hub, GGUF) sind noch deutsch.

## Grafikkarte oder CPU

Die eigene Engine rechnet auf der CPU. Die Grafikkarte nutzen `llama-server`, Ollama und LM Studio. Die Ampel rechnet deshalb gegen den Grafikspeicher nur, wenn ein solches Backend da ist, sonst gegen den Arbeitsspeicher, und sagt dazu, wogegen sie rechnet. Liegt `llama-server` vor, erscheint jede eigene GGUF-Datei zusätzlich als `llamacpp/…`; „Optimieren“ wechselt dorthin.

## Fertige Builds

Ein gepushter Tag `v…` baut App und Kommandozeile für Windows, macOS und Linux und legt die Archive in einen Release-Entwurf (`.github/workflows/release.yml`). Der Workflow ist noch nicht gelaufen; ein Installer und die Signatur fehlen.

## Backends

| Backend | Modelle | Voraussetzung |
|---|---|---|
| `llmcraft` | eigene GGUF-Dateien und der LM-Studio-Modellordner (ohne Kopie) | keine: die eigene Engine |
| `llamacpp` | dieselben Dateien, gerechnet von `llama-server` (z. B. auf der GPU) | optional: `llama-server` aus [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) in `%LOCALAPPDATA%\llmcraft\bin`, im `PATH` oder per `LLMCRAFT_LLAMA_SERVER` |
| `ollama` | was Ollama installiert hat | optional: laufendes Ollama (`OLLAMA_HOST`) |
| `lmstudio` | was LM Studio installiert hat | optional: laufender LM-Studio-Server (`LMSTUDIO_URL`) |

Modellnamen tragen das Backend als Präfix (`llmcraft/Qwen3-8B-Q4_K_M`, `ollama/qwen3:8b`). Ohne Präfix wird ein Name aufgelöst, solange er eindeutig ist. Ist dieselbe Datei über mehrere Backends erreichbar, gewinnt die eigene Engine. Alte Namen mit `llamacpp/` laufen ohne `llama-server` automatisch über die eigene Engine.

Die fremden Backends sind reine Umstiegshilfen. Laufen sie nicht, erscheint das nur als Hinweis und blockiert nichts.

## API-Server

```powershell
llmcraft-cli serve                       # http://127.0.0.1:11500/v1
llmcraft-cli serve --host 0.0.0.0 --token geheim   # im Heimnetz, nur mit Token
```

OpenAI-kompatibel: `GET /v1/models`, `POST /v1/chat/completions` mit und ohne Streaming. Denkschritte kommen getrennt als `reasoning_content`, `stream_options.include_usage` liefert die Tokenzahlen. `stop` wird unterstützt. Nicht unterstützte Parameter, die das Ergebnis ändern würden (`n > 1`, `tools`, `logprobs`, `response_format` außer Text, Bilder), werden mit `400` und Grund abgelehnt, unbekannte Zusatzfelder toleriert.

Auf localhost muss der `Host`-Kopf der Anfrage zu localhost passen; das schützt vor Webseiten, die den Browser per DNS-Rebinding auf den lokalen Server lenken. Trennt ein Client die Verbindung, endet die Rechnung.

Hinweis für Windows: Ein geladenes Modell ist als Datei gesperrt und lässt sich erst nach dem Entladen (Programm beenden oder anderes Modell laden) löschen oder überschreiben.

## Umgebungsvariablen

| Variable | Bedeutung |
|---|---|
| `LLMCRAFT_HOME` | legt Daten, Modelle, Einstellungen und Chats in einen Ordner; der Schlüsselbund wird dann nicht benutzt (für Tests und Agenten) |
| `LLMCRAFT_MODELS` | Modellordner (Vorgabe: der Modellordner der Suite) |
| `LLMCRAFT_CONFIG_DIR` | Ordner für `config.toml` |
| `CRAFT_I18N_DIR` | beim Bauen: ein Checkout von craft-i18n, dessen Kataloge mit eingebettet werden |
| `LLMCRAFT_LLAMA_SERVER` | Pfad zu `llama-server` (optional) |
| `LLMCRAFT_API_TOKEN` | Token für `serve` |
| `LLMCRAFT_THREADS` | Rechen-Threads der eigenen Engine (Vorgabe: physische Kerne, auf Apple Silicon die Leistungskerne) |
| `LLMCRAFT_NO_SIMD` | gesetzt: eigene Engine ohne AVX2-/NEON-Kern (zur Fehlersuche) |
| `RAYON_NUM_THREADS` | Rechen-Threads der eigenen Engine (Vorgabe: alle Kerne) |
| `HF_TOKEN` | Token für geschützte Hugging-Face-Repos; hat Vorrang vor dem Schlüsselbund |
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
| `llmc-commands` | Befehlsregister: jede Aktion ist ein Befehl (typisiert und als JSON) |
| `llmc-mcp` | MCP-Server über stdio, gestartet mit `llmcraft-cli mcp` |
| `llmc-l10n` | Texte der Oberflächen: englischer Quelltext, Übersetzung über `craft-i18n` |
| `llmc-cli` | `llmcraft-cli` |
| `llmc-app` | `llmcraft`, die Desktop-App auf dem Craft-Framework |

## Grundsätze

- **Nichts erfinden.** Fehlt ein Wert, zeigt die Ausgabe `—` mit Begründung statt einer Null.
- **Abgelehnt statt still ignoriert.** Optionen, die ein Backend nicht umsetzen kann, führen zu einer Fehlermeldung mit Grund. Beispiel: LM Studio übernimmt die Kontextlänge nur beim Laden, nicht pro Anfrage.
- **Der Sendevorgang ist sichtbar.** Die Ausgabe zeigt Phasen (lädt Modell, liest Prompt, schreibt) und meldet bei Stille, dass noch gerechnet wird.
