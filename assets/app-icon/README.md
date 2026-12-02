# LLM Craft – App-Icon

**Tier:** ein Papagei (Ara). Papageien hören zu und sprechen nach, was sie gelernt haben; das passt zu Sprachmodellen und ist auf einer kleinen Kachel gut zu erkennen. Der Rabe, der zuerst hier stand, gehört in der Suite schon zu Craft Anything.

**Stil:** wie die Crafting Apps (FilmCraft: Eule, VectorCraft: Drache): ein gestochenes Porträt, Kopf und Schultern formatfüllend auf einer vollflächigen Farbkachel, ohne Rahmen; der Körper läuft aus der Kachel. Der Papagei ist hell und in **Schwarzlinien-Gravur** gezeichnet: Papierflächen mit Tintenschraffur in Bögen um das Auge, das helle Gesichtsfeld des Aras mit feinen Federreihen, der Oberschnabel hell, der Unterschnabel dunkel, Hals und Schultern als Federschuppen.

**Farben** (genau drei):

| Farbe | Hex | Wofür |
|---|---|---|
| Tinte | `#0b0b0c` | Linien, Schraffur, Unterschnabel, Umriss |
| Papier | `#efe9dc` | Gefieder, Gesichtsfeld, Oberschnabel |
| LLM-Craft-Farbe (Petrol) | `#2c7a87` | die Kachel; zugleich der Akzent der App |

**Kachel:** `viewBox="0 0 512 512"`, abgerundetes Quadrat mit `rx=112`, beschnitten – wie in der Suite.

**Herkunft:** ein eigener Entwurf, programmatisch aus Pfaden erzeugt (`_tools/parrot.py`), nach keiner Vorlage und nicht aus einer Zeichnung vektorisiert wie die übrigen Crafts. Wer eine ArtCraft-Zeichnung des Papageis anfertigt, ersetzt `llmcraft.svg` und erzeugt die Dateien neu; Name, Farben und Kachel bleiben.

## Dateien

| Datei | Was | Genutzt von |
|---|---|---|
| `llmcraft.svg` | Hauptfassung mit allen Details (ca. 780 KB) | Quelle für 128 px und größer |
| `llmcraft-small.svg` | vereinfachte Fassung: Silhouette, Auge, dunkler Unterschnabel | Quelle für 16 bis 64 px, `hicolor/scalable` |
| `llmcraft-1024.png` | volle Kachel, 1024 px | Doku, Store-Einträge |
| `llmcraft.ico` | Windows-Icon, 16 bis 256 px | `crates/llmc-app/build.rs` (in die `.exe` eingebettet) |
| `hicolor/<größe>/apps/llmcraft.png` | Linux-Themensymbole 16 bis 512 px; 256 px ist auch das Fenster-Icon, 128 px das Logo in der Seitenleiste | App, `llmcraft-cli install-shortcut` |
| `hicolor/scalable/apps/llmcraft.svg` | skalierbares Linux-Symbol | wie oben |
| `_tools/parrot.py` | Erzeuger der beiden SVGs | Neu erzeugen |
| `_tools/render.js` | rendert die PNGs mit Playwright/Chromium | Neu erzeugen |

## Wie es zu den Systemen kommt

- **Windows:** `build.rs` bettet `llmcraft.ico` mit `winresource` ein (Taskleiste, Startmenü, Explorer, Alt-Tab); `install-shortcut` setzt die Verknüpfung auf das Icon der `.exe`.
- **Linux:** `install-shortcut` legt die PNGs unter `~/.local/share/icons/hicolor/` ab und schreibt `Icon=llmcraft` und `StartupWMClass=llmcraft` in den `.desktop`-Eintrag. Die App meldet sich als `llmcraft`, so ordnet das Dock das Fenster zu.
- **Zur Laufzeit:** die App setzt das Fenster-Icon selbst (`ViewportCommand::Icon`).

## Neu erzeugen

```sh
cd assets/app-icon
python3 _tools/parrot.py llmcraft.svg
python3 _tools/parrot.py llmcraft-small.svg --small
cp llmcraft-small.svg hicolor/scalable/apps/llmcraft.svg
node _tools/render.js llmcraft.svg 128:hicolor/128x128/apps/llmcraft.png 256:hicolor/256x256/apps/llmcraft.png 512:hicolor/512x512/apps/llmcraft.png 1024:llmcraft-1024.png
node _tools/render.js llmcraft-small.svg 16:hicolor/16x16/apps/llmcraft.png 24:hicolor/24x24/apps/llmcraft.png 32:hicolor/32x32/apps/llmcraft.png 48:hicolor/48x48/apps/llmcraft.png 64:hicolor/64x64/apps/llmcraft.png
convert hicolor/{16x16,24x24,32x32,48x48,64x64,128x128,256x256}/apps/llmcraft.png llmcraft.ico
```

128 px und größer kommen aus `llmcraft.svg`, 16 bis 64 px aus `llmcraft-small.svg`. Das `.ico` setzt ImageMagick zusammen.
