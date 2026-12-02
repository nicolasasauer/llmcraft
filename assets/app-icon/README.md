# LLM Craft – App-Icon

**Tier:** ein Rabe. Hugin („Gedanke“) und Munin („Erinnerung“), Odins Raben, fliegen aus, sammeln Wissen und erzählen es weiter – das passt zu Sprachmodellen. Raben gelten zudem als klug und können Stimmen nachahmen.

**Stil:** wie die Crafting Apps (FilmCraft: Eule, VectorCraft: Drache): ein gestochenes Porträt, Kopf und Schultern formatfüllend auf einer vollflächigen Farbkachel, ohne Rahmen; der Körper läuft aus der Kachel. Weil ein Rabe schwarz ist, ist er in **Weißlinien-Gravur** gezeichnet: Tintenflächen mit hellen Federästen, Federkanten und einem Glanzband über Scheitel und Brust.

**Farben** (genau drei):

| Farbe | Hex | Wofür |
|---|---|---|
| Tinte | `#0b0b0c` | Gefieder, Linien, Umriss |
| Papier | `#efe9dc` | helle Linien, Auge, Schnabelglanz |
| LLM-Craft-Farbe (Petrol) | `#2c7a87` | die Kachel; zugleich der Akzent der App |

**Kachel:** `viewBox="0 0 512 512"`, abgerundetes Quadrat mit `rx=112`, beschnitten – wie in der Suite.

**Herkunft:** ein Entwurf, programmatisch aus Pfaden erzeugt (`_tools/raven.py`), nicht aus einer Zeichnung vektorisiert wie die übrigen Crafts. Wer eine ArtCraft-Zeichnung des Raben anfertigt, ersetzt `llmcraft.svg` und erzeugt die Dateien neu; Name, Farben und Kachel bleiben.

## Dateien

| Datei | Was | Genutzt von |
|---|---|---|
| `llmcraft.svg` | Hauptfassung mit allen Details (ca. 850 KB) | Quelle für 128 px und größer |
| `llmcraft-small.svg` | vereinfachte Fassung: Silhouette, Auge, Schnabelspalt | Quelle für 16 bis 64 px, `hicolor/scalable` |
| `llmcraft-1024.png` | volle Kachel, 1024 px | Doku, Store-Einträge |
| `llmcraft.ico` | Windows-Icon, 16 bis 256 px | `crates/llmc-app/build.rs` (in die `.exe` eingebettet) |
| `hicolor/<größe>/apps/llmcraft.png` | Linux-Themensymbole 16 bis 512 px; 256 px ist auch das Fenster-Icon, 128 px das Logo in der Seitenleiste | App, `llmcraft-cli install-shortcut` |
| `hicolor/scalable/apps/llmcraft.svg` | skalierbares Linux-Symbol | wie oben |
| `_tools/raven.py`, `_tools/raven_small.py` | Erzeuger der beiden SVGs | Neu erzeugen |

## Wie es zu den Systemen kommt

- **Windows:** `build.rs` bettet `llmcraft.ico` mit `winresource` ein (Taskleiste, Startmenü, Explorer, Alt-Tab); `install-shortcut` setzt die Verknüpfung auf das Icon der `.exe`.
- **Linux:** `install-shortcut` legt die PNGs unter `~/.local/share/icons/hicolor/` ab und schreibt `Icon=llmcraft` und `StartupWMClass=llmcraft` in den `.desktop`-Eintrag. Die App meldet sich als `llmcraft`, so ordnet das Dock das Fenster zu.
- **Zur Laufzeit:** die App setzt das Fenster-Icon selbst (`ViewportCommand::Icon`).

## Neu erzeugen

```sh
python3 assets/app-icon/_tools/raven.py assets/app-icon/llmcraft.svg
python3 assets/app-icon/_tools/raven_small.py assets/app-icon/llmcraft-small.svg
```

Die PNGs rendert ein beliebiger SVG-Renderer (resvg, Inkscape, ein Browser): 128 bis 512 px aus `llmcraft.svg`, 16 bis 64 px aus `llmcraft-small.svg`. Das `.ico` setzt ImageMagick zusammen:

```sh
cd assets/app-icon
convert hicolor/{16x16,24x24,32x32,48x48,64x64,128x128,256x256}/apps/llmcraft.png llmcraft.ico
```
