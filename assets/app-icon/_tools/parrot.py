"""Erzeugt das LLM-Craft-Icon: ein gestochener Papagei (Ara) auf einer Kachel.

Drei Farben wie die Suite: Tinte, Papier und die Feldfarbe von LLM Craft.

Aufruf: python3 parrot.py <ausgabe.svg> [--small]
`--small` schreibt die vereinfachte Fassung für 16 bis 64 px.
"""
import math
import random
import sys

INK = "#0b0b0c"
PAPER = "#efe9dc"
FIELD = "#2c7a87"  # Petrol: LLM-Craft-Farbe

rnd = random.Random(11)


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def P(*pts):
    return " ".join(f"{f(x)} {f(y)}" for x, y in pts)


# ---------------------------------------------------------------- Umrisse
# Kopf nach links, der große Hakenschnabel links, Hals und Schultern laufen
# unten und rechts aus der Kachel.
BODY = (
    "M205 128"
    " C150 120 96 160 92 220"            # Oberschnabel, First
    " C90 262 104 296 130 318"           # Haken bis zur Spitze
    " C136 290 150 268 176 256"          # Schneide zurück zum Schnabelwinkel
    " C166 278 168 302 182 318"          # Unterschnabel
    " C200 326 222 318 234 300"
    " C236 320 232 344 222 362"          # Kehle
    " C190 410 160 470 150 540"          # Brust
    " L540 540 L540 360"                 # unten und rechts aus der Kachel
    " C470 330 436 280 440 232"          # Nacken
    " C448 170 420 114 364 92"           # Hinterkopf
    " C310 70 240 86 205 128 Z"          # Scheitel
)

UPPER = (
    "M205 128 C150 120 96 160 92 220 C90 262 104 296 130 318"
    " C136 290 150 268 176 256 C196 246 214 240 232 236"
    " C226 200 218 160 205 128 Z"
)

LOWER = (
    "M176 256 C166 278 168 302 182 318 C200 326 222 318 234 300"
    " C238 280 236 258 232 236 C214 240 196 246 176 256 Z"
)

HEAD = (
    "M205 128 C240 86 310 70 364 92 C420 114 448 170 440 232"
    " C438 262 446 290 462 312 C400 326 300 330 232 306"
    " C236 284 236 260 232 236 C226 200 218 160 205 128 Z"
)

EYE = (286, 190)
# Das nackte Gesichtsfeld des Aras: hell, mit feinen Federreihen.
FACE = (276, 206, 66, 60)


def in_face(x, y, grow=0.0):
    cx, cy, rx, ry = FACE
    return ((x - cx) / (rx + grow)) ** 2 + ((y - cy) / (ry + grow)) ** 2 < 1


def shade(x, y):
    """0 = Licht, 1 = Schatten. Licht von links oben."""
    s = 0.25 + (x - 200) / 520 + (y - 120) / 900
    # Schatten unter dem Kopf auf dem Hals
    s += 0.35 * math.exp(-((y - 318) / 34) ** 2) * (1 if x > 236 else 0)
    # Glanz auf dem Scheitel
    s -= 0.3 * math.exp(-(((x - 300) / 70) ** 2 + ((y - 112) / 26) ** 2))
    return max(0.0, min(1.0, s))


def small():
    ex, ey = EYE
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><defs><clipPath id="t"><rect width="512" height="512" rx="112"/></clipPath></defs><g clip-path="url(#t)">
<rect width="512" height="512" fill="{FIELD}"/>
<path d="{BODY}" fill="{PAPER}" stroke="{INK}" stroke-width="14" stroke-linejoin="round"/>
<path d="{LOWER}" fill="{INK}"/>
<path d="M205 128 C218 160 226 200 232 236" fill="none" stroke="{INK}" stroke-width="12" stroke-linecap="round"/>
<path d="M250 372 C300 352 360 352 420 372" fill="none" stroke="{INK}" stroke-width="12" stroke-linecap="round"/>
<path d="M226 440 C290 414 370 414 450 440" fill="none" stroke="{INK}" stroke-width="12" stroke-linecap="round"/>
<circle cx="{ex}" cy="{ey}" r="30" fill="{INK}"/>
<circle cx="{ex}" cy="{ey}" r="17" fill="{PAPER}"/>
<circle cx="{ex}" cy="{ey}" r="9" fill="{INK}"/>
</g></svg>'''


def feather(x, y, ang, length, width, dark):
    """Eine helle Konturfeder: Papierfläche, Tintenrand, Äste je nach Schatten."""
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy, dx
    n = 16
    left, right = [], []

    def half(t):
        if t < 0.75:
            return width * math.sin(math.pi * (0.2 + 0.8 * t) / 1.6) ** 0.6
        return width * math.sqrt(max(0.0, 1 - ((t - 0.75) / 0.25) ** 2)) * 0.97

    for i in range(n + 1):
        t = i / n
        w = half(t)
        cx, cy = x + dx * length * t, y + dy * length * t
        left.append((cx + nx * w, cy + ny * w))
        right.append((cx - nx * w, cy - ny * w))
    pts = left + right[::-1]
    d = "M" + " L".join(P(p) for p in pts) + " Z"
    s = [f'<path d="{d}" fill="{PAPER}" stroke="{INK}" stroke-width="{f(1.5 + 1.2 * dark)}" stroke-linejoin="round"/>']
    # Äste: Tintenlinien vom Schaft schräg zur Spitze, auf der Schattenseite kräftiger
    k = 6
    for side in (1, -1):
        for i in range(k):
            t = 0.2 + 0.72 * (i + 0.5) / k
            cx, cy = x + dx * length * t, y + dy * length * t
            reach = half(t) * 0.84
            ex = cx + side * nx * reach + dx * reach * 0.7
            ey = cy + side * ny * reach + dy * reach * 0.7
            sw = 0.5 + 2.2 * dark * (1.0 if side == -1 else 0.55)
            if sw < 0.7:
                continue
            s.append(f'<path d="M{P((cx, cy))} L{P((ex, ey))}" stroke="{INK}" stroke-width="{f(sw)}" stroke-linecap="round"/>')
    s.append(
        f'<path d="M{P((x + dx * length * 0.15, y + dy * length * 0.15))} L{P((x + dx * length * 0.9, y + dy * length * 0.9))}"'
        f' stroke="{INK}" stroke-width="{f(0.8 + 0.8 * dark)}" stroke-linecap="round"/>'
    )
    return s


def full():
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">']
    out.append('<defs><clipPath id="t"><rect width="512" height="512" rx="112"/></clipPath>')
    out.append(f'<clipPath id="b"><path d="{BODY}"/></clipPath>')
    out.append(f'<clipPath id="u"><path d="{UPPER}"/></clipPath>')
    out.append(f'<clipPath id="l"><path d="{LOWER}"/></clipPath></defs>')
    out.append('<g clip-path="url(#t)">')
    out.append(f'<rect width="512" height="512" fill="{FIELD}"/>')
    out.append(f'<path d="{BODY}" fill="{PAPER}"/>')

    # ------------------------------------------------------------ Hals und Schultern: Federn
    feathers = []
    for row in range(15):
        for k in range(22):
            x = 150 + k * 19 + (row % 2) * 9.5 + rnd.uniform(-2.5, 2.5)
            y = 292 + row * 17 + rnd.uniform(-2.5, 2.5)
            ang = math.radians(92 - (x - 300) * 0.10 + rnd.uniform(-6, 6))
            size = 30 + (y - 290) * 0.045 + rnd.uniform(-3, 4)
            feathers.append((y, feather(x, y, ang, size, 11, 0.65 * shade(x, y))))
    feathers.sort(key=lambda t: -t[0])
    out.append('<g clip-path="url(#b)">')
    for _, s in feathers:
        out.extend(s)
    out.append("</g>")

    # ------------------------------------------------------------ Kopf
    # Der Kopf deckt den Federansatz ab: Papierfläche, dann Schraffur in Bögen
    # um das Auge. Das Gesichtsfeld bleibt hell.
    out.append(f'<path d="{HEAD}" fill="{PAPER}"/>')
    h = [f'<g clip-path="url(#b)" fill="none" stroke="{INK}" stroke-linecap="round">']
    ex, ey = EYE
    for r in range(30, 230, 5):
        step = max(2.2, 150 / r)
        a0 = -200.0
        while a0 < 160:
            a = math.radians(a0 + r * 0.9)
            b = math.radians(a0 + r * 0.9 + step * 0.78)
            x1, y1 = ex + r * math.cos(a), ey + 0.9 * r * math.sin(a)
            x2, y2 = ex + r * math.cos(b), ey + 0.9 * r * math.sin(b)
            a0 += step
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if in_face(mx, my, 4) or my > 318 + 0.05 * (mx - 240) or mx < 206:
                continue
            w = 0.5 + 3.0 * shade(mx, my) ** 1.2
            h.append(f'<path d="M{P((x1, y1))} L{P((x2, y2))}" stroke-width="{f(w)}"/>')
    h.append("</g>")
    out.extend(h)

    # Gesichtsfeld: feine Federreihen als kurze Striche in Bögen unter dem Auge
    cx, cy, rx, ry = FACE
    out.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{PAPER}" stroke="{INK}" stroke-width="1.6"/>')
    for row in range(5):
        r = 30 + row * 9
        for a0 in range(20, 200, 9):
            a = math.radians(a0 + row * 4)
            x1, y1 = ex - 6 + r * math.cos(a), ey + 4 + r * 0.9 * math.sin(a)
            if not in_face(x1, y1, -5):
                continue
            x2, y2 = x1 + 4.5 * math.cos(a + 1.5), y1 + 4.5 * math.sin(a + 1.5)
            out.append(f'<path d="M{P((x1, y1))} L{P((x2, y2))}" stroke="{INK}" stroke-width="1.7" stroke-linecap="round"/>')

    # ------------------------------------------------------------ Schnabel
    out.append(f'<path d="{UPPER}" fill="{PAPER}"/>')
    u = [f'<g clip-path="url(#u)" fill="none" stroke="{INK}" stroke-linecap="round">']
    # Schraffur folgt dem Bogen des Hakens; zur Schneide hin dichter und kräftiger
    for i in range(1, 15):
        t = i / 15
        w = 0.6 + 2.6 * t ** 1.6
        u.append(
            f'<path d="M{f(205 + 26 * t)} {f(134 + 100 * t)}'
            f' C{f(150 + 44 * t)} {f(122 + 96 * t)} {f(96 + 50 * t)} {f(160 + 66 * t)} {f(94 + 44 * t)} {f(222 + 40 * t)}'
            f' C{f(94 + 40 * t)} {f(262 + 22 * t)} {f(106 + 24 * t)} {f(294 + 8 * t)} 130 318" stroke-width="{f(w)}"/>'
        )
    u.append("</g>")
    out.extend(u)
    out.append(f'<path d="{LOWER}" fill="{INK}"/>')
    lo = [f'<g clip-path="url(#l)" fill="none" stroke="{PAPER}" stroke-linecap="round">']
    for i in range(6):
        lo.append(
            f'<path d="M{186 + i * 8} {f(262 - i * 2.5)} C{178 + i * 8} {284 - i} {184 + i * 7} {304 + i} {198 + i * 7} {314 - i}"'
            f' stroke-width="{f(1.8 - i * 0.2)}"/>'
        )
    lo.append("</g>")
    out.extend(lo)
    # Schnabelwurzel mit Nasenloch
    out.append(f'<path d="M205 128 C218 160 226 200 232 236" fill="none" stroke="{INK}" stroke-width="3.4" stroke-linecap="round"/>')
    out.append(f'<ellipse cx="203" cy="158" rx="5.5" ry="4" fill="{INK}"/>')
    # Umrisse des Schnabels
    out.append(f'<path d="{UPPER}" fill="none" stroke="{INK}" stroke-width="4" stroke-linejoin="round"/>')
    out.append(f'<path d="{LOWER}" fill="none" stroke="{INK}" stroke-width="4" stroke-linejoin="round"/>')

    # ------------------------------------------------------------ Auge
    out.append(f'<circle cx="{ex}" cy="{ey}" r="21" fill="{INK}"/>')
    out.append(f'<circle cx="{ex}" cy="{ey}" r="15" fill="{PAPER}"/>')
    out.append(f'<circle cx="{ex}" cy="{ey}" r="8.5" fill="{INK}"/>')
    out.append(f'<circle cx="{ex - 3}" cy="{ey - 3.5}" r="2.8" fill="{PAPER}"/>')

    # ------------------------------------------------------------ Kontur
    out.append(f'<path d="{BODY}" fill="none" stroke="{INK}" stroke-width="5" stroke-linejoin="round"/>')
    out.append("</g></svg>")
    return "\n".join(out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    with open(args[0], "w") as fh:
        fh.write(small() if "--small" in sys.argv else full())
