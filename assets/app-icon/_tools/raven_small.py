"""Vereinfachte Fassung des LLM-Craft-Raben für kleine Größen (16 bis 64 px).

Aufruf: python3 raven_small.py <ausgabe.svg>
"""
import importlib.util
import os
import sys

out_path = sys.argv[1] if len(sys.argv) > 1 else "llmcraft-small.svg"
# raven.py schreibt beim Laden seine Fassung; hier nach /dev/null.
sys.argv = [sys.argv[0], os.devnull]
spec = importlib.util.spec_from_file_location("gen", __file__.replace("raven_small.py", "raven.py"))
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
INK, PAPER, FIELD, BODY, BEAK, EYE = g.INK, g.PAPER, g.FIELD, g.BODY, g.BEAK, g.EYE
ex, ey = EYE
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><defs><clipPath id="t"><rect width="512" height="512" rx="112"/></clipPath></defs><g clip-path="url(#t)">
<rect width="512" height="512" fill="{FIELD}"/>
<path d="{BODY}" fill="{INK}"/>
<path d="M70 213 C120 214 175 218 226 222" fill="none" stroke="{PAPER}" stroke-width="7" stroke-linecap="round"/>
<path d="M120 190 C160 176 200 166 236 158" fill="none" stroke="{PAPER}" stroke-width="6" stroke-linecap="round"/>
<path d="M330 330 C380 380 420 420 450 512" fill="none" stroke="{PAPER}" stroke-width="9" stroke-linecap="round"/>
<path d="M380 300 C430 340 470 380 500 450" fill="none" stroke="{PAPER}" stroke-width="9" stroke-linecap="round"/>
<circle cx="{ex}" cy="{ey}" r="26" fill="{PAPER}"/>
<circle cx="{ex}" cy="{ey}" r="15" fill="{INK}"/>
<circle cx="{ex - 5}" cy="{ey - 5}" r="5" fill="{PAPER}"/>
</g></svg>'''
with open(out_path, "w") as fh:
    fh.write(svg)
