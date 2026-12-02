"""Erzeugt den Entwurf des LLM-Craft-Icons: ein gravierter Rabe auf einer Kachel.

Drei Farben wie die Suite: Tinte, Papier und die Feldfarbe von LLM Craft.
Aufruf: python3 gen.py <ausgabe.svg>
"""
import math
import random
import sys

INK = "#0b0b0c"
PAPER = "#efe9dc"
FIELD = "#2c7a87"  # Petrol: LLM-Craft-Farbe

rnd = random.Random(7)
out = []


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def P(*pts):
    return " ".join(f"{f(x)} {f(y)}" for x, y in pts)


# ---------------------------------------------------------------- Umriss
# Kopf nach links, Schnabel links, Hals und Brust laufen unten aus der Kachel,
# der Flügel rechts unten.
BODY = (
    "M62 214"
    " C104 190 150 172 196 163"          # Schnabelfirst
    " C214 159 228 156 240 150"          # Stirnansatz
    " C258 120 292 102 330 100"          # Stirn bis Scheitel
    " C372 98 404 116 420 146"           # Hinterkopf
    " C432 168 436 190 446 214"          # Nacken
    " C470 262 500 296 540 318"          # Rücken
    " L540 540 L166 540"                 # unten aus der Kachel
    " C168 488 176 446 190 410"          # Brust
    " C176 404 188 392 180 384"          # Kehlfedern (zottig)
    " C196 372 182 360 196 350"
    " C184 340 198 332 192 320"
    " C206 312 196 300 210 292"
    " C202 280 216 274 212 262"
    " C222 256 216 246 226 240"          # Kinn
    " C196 236 150 232 112 226"          # Unterschnabel
    " C92 223 74 219 62 214 Z"
)

BEAK = (
    "M62 214 C104 190 150 172 196 163 C214 159 228 156 240 150"
    " C246 170 246 196 238 214 C234 226 230 236 226 240"
    " C196 236 150 232 112 226 C92 223 74 219 62 214 Z"
)

EYE = (300, 168)

out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">')
out.append('<defs><clipPath id="t"><rect width="512" height="512" rx="112"/></clipPath>')
out.append(f'<clipPath id="b"><path d="{BODY}"/></clipPath>')
out.append(f'<clipPath id="k"><path d="{BEAK}"/></clipPath></defs>')
out.append('<g clip-path="url(#t)">')
out.append(f'<rect width="512" height="512" fill="{FIELD}"/>')
out.append(f'<path d="{BODY}" fill="{PAPER}"/>')

# ---------------------------------------------------------------- Grundschraffur
# Ein Rabe ist schwarz: das ganze Gefieder bekommt dichte Linien, nur Glanzbänder
# bleiben offen. Die Linien folgen grob der Körperform (leicht gebogen).
g = ['<g clip-path="url(#b)" fill="none" stroke="%s" stroke-linecap="round">' % INK]


def sheen(x, y):
    """0 = Glanz (offen), 1 = Schatten (dicht)."""
    # Glanzband über Scheitel und Hinterkopf
    d_crown = abs(math.hypot(x - 330, (y - 200) * 1.1) - 82)
    s = min(1.0, d_crown / 26)
    # Glanz auf der Brust
    d_chest = math.hypot((x - 250) * 0.8, y - 400)
    s = min(s, 0.35 + d_chest / 160)
    # Wangenbereich um das Auge etwas heller
    d_eye = math.hypot(x - EYE[0], y - EYE[1])
    if d_eye < 46:
        s = min(s, 0.45 + d_eye / 120)
    return max(0.0, min(1.0, s))


step = 5.2
for i in range(-40, 160):
    pts = []
    for j in range(0, 64):
        x = -60 + i * step + j * 2.0
        y = 60 + j * 8.0
        # leichte Biegung, damit es nach Stich aussieht
        x += 10 * math.sin(y / 70.0)
        pts.append((x, y))
    # Linie in Abschnitte zerlegen, Breite je nach Schatten
    for a, b in zip(pts, pts[1:]):
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        s = sheen(mx, my)
        w = 3.4 + 1.6 * s
        if w < 0.9:
            continue
        g.append(f'<path d="M{P(a)} L{P(b)}" stroke-width="{f(w)}"/>')
g.append("</g>")
out.extend(g)

# ---------------------------------------------------------------- Federn
# Schuppenartige Konturfedern auf Hals, Brust und Rücken, Deckfedern und
# Schwungfedern auf dem Flügel. Von hinten nach vorn gezeichnet.


def feather(x, y, ang, length, width, light=0.5, barbs=6, pointed=False):
    """Eine dunkle Feder in Weisslinien-Gravur: Tintenflaeche, helle Aeste."""
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy, dx
    n = 18
    left, right = [], []
    for i in range(n + 1):
        t = i / n
        if pointed:
            w = width * (math.sin(math.pi * min(1, t * 1.05)) ** 0.8) * (1 - 0.55 * t)
        else:
            w = width * (math.sin(math.pi * (0.15 + 0.85 * t)) ** 0.5 if t < 0.8 else math.sqrt(max(0, 1 - ((t - 0.8) / 0.2) ** 2)) * 0.96)
        cx, cy = x + dx * length * t, y + dy * length * t
        left.append((cx + nx * w, cy + ny * w))
        right.append((cx - nx * w, cy - ny * w))
    pts = left + right[::-1]
    d = "M" + " L".join(P(p) for p in pts) + " Z"
    s = [f'<path d="{d}" fill="{INK}" stroke="{INK}" stroke-width="1.6" stroke-linejoin="round"/>']
    # Aeste: helle Linien vom Schaft schraeg zur Spitze hin
    k = barbs
    for side in (1, -1):
        for i in range(k):
            t = 0.12 + 0.8 * (i + 0.5) / k
            cx, cy = x + dx * length * t, y + dy * length * t
            if pointed:
                w = width * (math.sin(math.pi * min(1, t * 1.05)) ** 0.8) * (1 - 0.55 * t)
            else:
                w = width * (math.sin(math.pi * (0.15 + 0.85 * t)) ** 0.5 if t < 0.8 else math.sqrt(max(0, 1 - ((t - 0.8) / 0.2) ** 2)) * 0.96)
            reach = w * 0.86
            ex = cx + side * nx * reach + dx * reach * 0.75
            ey = cy + side * ny * reach + dy * reach * 0.75
            lit = light if side == 1 else light * 0.45
            sw = 0.35 + 1.3 * lit
            if sw < 0.5:
                continue
            s.append(f'<path d="M{P((cx, cy))} L{P((ex, ey))}" stroke="{PAPER}" stroke-width="{f(sw)}" stroke-linecap="round"/>')
    # Schaft
    if light > 0.25:
        s.append(f'<path d="M{P((x, y))} L{P((x + dx * length * 0.88, y + dy * length * 0.88))}" stroke="{PAPER}" stroke-width="{f(0.6 + light)}" stroke-linecap="round"/>')
    # heller Rand an der Spitze
    tip_pts = pts[n - 8:n + 9]
    if light > 0.05:
        s.append('<path d="M' + " L".join(P(p) for p in tip_pts) + f'" fill="none" stroke="{PAPER}" stroke-width="{f(0.9 + 1.9 * light)}" stroke-linecap="round" transform="translate({f(-dx * 1.6)} {f(-dy * 1.6)})"/>')
    return s


feathers = []


def light_at(x, y):
    # Licht von links oben; Glanz auf der Brust und am Flügelbug
    l = 0.25 + 0.55 * (1 - sheen(x, y))
    l -= max(0, (x - 380)) / 400
    return max(0.12, min(0.95, l))


# Schwungfedern
for k in range(8):
    x = 318 + k * 27 + rnd.uniform(-3, 3)
    y = 400 + k * 9
    ang = math.radians(74 - k * 3.5 + rnd.uniform(-2, 2))
    feathers.append((0 - k, feather(x, y, ang, 170, 20, max(0.45, light_at(x, y)), 12)))

# grosse Deckfedern auf dem Flügel
for row in range(5):
    for k in range(8 - row):
        x = 312 + k * 27 + row * 13 + rnd.uniform(-4, 4)
        y = 286 + row * 28 + k * 10 + rnd.uniform(-4, 4)
        if x > 530:
            continue
        ang = math.radians(66 + rnd.uniform(-5, 5))
        feathers.append((10000 - y, feather(x, y, ang, 66 - row * 3, 15, max(0.4, light_at(x, y)), 7)))

# Konturfedern auf Hals, Brust und Rücken
for row in range(16):
    for k in range(14):
        x = 198 + k * 19 + (row % 2) * 9.5 + rnd.uniform(-3, 3)
        y = 236 + row * 17 + rnd.uniform(-3, 3)
        if y < 226 + max(0, (x - 350)) * 0.25:
            continue
        if x > 296 + (y - 226) * 0.85 and y > 280:
            continue
        if x > 430 + (y - 210) * 0.6:
            continue
        ang = math.radians(95 - (x - 240) * 0.18 + rnd.uniform(-8, 8))
        size = 34 + rnd.uniform(-4, 6)
        feathers.append((20000 - y, feather(x, y, ang, size, 11.5, light_at(x, y), 5)))

# Kehlfedern: spitz und zottig, hängen über den Umriss
for i in range(16):
    t = i / 15
    x = 228 - 46 * t + rnd.uniform(-3, 3)
    y = 236 + 170 * t + rnd.uniform(-2, 2)
    ang = math.radians(104 + rnd.uniform(-8, 8))
    feathers.append((30000 - y, feather(x, y, ang, 46 + rnd.uniform(-6, 8), 9, light_at(x, y) + 0.15, 6, pointed=True)))

feathers.sort(key=lambda t: t[0])
out.append('<g>')
for _, s in feathers:
    out.extend(s)
out.append("</g>")

# ---------------------------------------------------------------- Kopf: feine Konturschraffur
h = ['<g clip-path="url(#b)" fill="none" stroke="%s" stroke-linecap="round">' % PAPER]
for r in range(22, 150, 5):
    for a0 in range(0, 360, 6):
        a = math.radians(a0 + r * 0.7)
        b = math.radians(a0 + r * 0.7 + 5.2)
        x1, y1 = EYE[0] + r * math.cos(a), EYE[1] + r * 0.88 * math.sin(a)
        x2, y2 = EYE[0] + r * math.cos(b), EYE[1] + r * 0.88 * math.sin(b)
        if y1 > 240 or x1 < 238:
            continue
        s = sheen((x1 + x2) / 2, (y1 + y2) / 2)
        w = 0.3 + 1.9 * (1 - s)
        if w < 0.45:
            continue
        h.append(f'<path d="M{P((x1, y1))} L{P((x2, y2))}" stroke-width="{f(w)}"/>')
h.append("</g>")
out.extend(h)

# ---------------------------------------------------------------- Schnabel
out.append(f'<path d="{BEAK}" fill="{PAPER}"/>')
kb = ['<g clip-path="url(#k)" fill="none" stroke="%s" stroke-linecap="round">' % INK]
# Längsschraffur, unten dichter
for i in range(0, 22):
    yoff = i * 3.4
    w = 1.0 + 2.6 * min(1, (i / 21) * 2.2) ** 0.8
    kb.append(f'<path d="M58 {f(206 + yoff)} C110 {f(186 + yoff * 1.05)} 170 {f(168 + yoff * 1.1)} 250 {f(152 + yoff * 1.15)}" stroke-width="{f(w)}"/>')
# Querstriche an der Spitze
for i in range(8):
    x = 70 + i * 6
    kb.append(f'<path d="M{x} {f(206 - i * 1.6)} L{x + 8} {f(224 - i * 0.4)}" stroke-width="1"/>')
kb.append("</g>")
out.extend(kb)
# Schnabelspalt
out.append(f'<path d="M64 214 C110 214 170 218 228 222" fill="none" stroke="{INK}" stroke-width="3.2" stroke-linecap="round"/>')
# Nasenborsten über der Schnabelwurzel
for i in range(26):
    x = 214 + i * 2.4 + rnd.uniform(-1, 1)
    y = 154 + (i % 5) * 4 + rnd.uniform(-1, 1)
    out.append(f'<path d="M{f(x)} {f(y)} Q{f(x - 14)} {f(y + 2)} {f(x - 30 - rnd.uniform(0, 8))} {f(y + 12)}" fill="none" stroke="{INK}" stroke-width="1.3" stroke-linecap="round"/>')
for i in range(18):
    x = 216 + i * 2.6
    y = 156 + (i % 4) * 4
    out.append(f'<path d="M{f(x)} {f(y + 2)} Q{f(x - 12)} {f(y + 4)} {f(x - 26)} {f(y + 13)}" fill="none" stroke="{PAPER}" stroke-width="0.9" stroke-linecap="round"/>')

# ---------------------------------------------------------------- Auge
ex, ey = EYE
out.append(f'<circle cx="{ex}" cy="{ey}" r="17" fill="{PAPER}" stroke="{INK}" stroke-width="2.4"/>')
out.append(f'<circle cx="{ex}" cy="{ey}" r="12.5" fill="{INK}"/>')
out.append(f'<circle cx="{ex - 4}" cy="{ey - 4.5}" r="3.6" fill="{PAPER}"/>')
out.append(f'<path d="M{ex - 24} {ey - 6} Q{ex} {ey - 30} {ex + 26} {ey - 8}" fill="none" stroke="{INK}" stroke-width="2"/>')

# ---------------------------------------------------------------- Kontur
out.append(f'<path d="{BODY}" fill="none" stroke="{INK}" stroke-width="5" stroke-linejoin="round"/>')
out.append("</g></svg>")

with open(sys.argv[1], "w") as fh:
    fh.write("\n".join(out))
