"""Shared SVG drawing kit for the Paper #1 (Chemical Science) figures.

Keeps the RSC geometry (170.5 mm wide, Arial >= 7 pt, 600 dpi RGB TIFF) and the meaning
of each colour identical across Figs. 1-5. All coordinates are in canvas units:
1000 units = 170.5 mm, so a 14.5-unit font is 7.01 pt.
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
RUNS = ROOT / "results"
OUT_DIR = ROOT / "outputs" / "figures"
CHARACTER_DIR = ROOT / "brand" / "character"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

W = 1000.0
WIDTH_MM = 170.5
PT_PER_UNIT = (WIDTH_MM / 25.4) * 72.0 / W

INK = "#111827"
MUTED = "#4B5563"
HAIR = "#D8DCE0"
GRID = "#ECEFF2"

OMNI_TEAL = "#00796B"  # Baby-Omni, the distilled compact student
TEAL_FILL = "#E3F1EF"
SLATE = "#7B8794"  # CheMeleon, and "no clear effect"
AMBER = "#D97706"  # Monroe (3D teacher); PCA in Fig. 1
PURPLE = "#6B5B95"  # RoFE compression; Mordred descriptors in Fig. 2a
SKY = "#4C96C6"  # MiniMol
CHARCOAL = "#374151"  # classical descriptors and other controls
BLUE = "#0072B2"
BLUE_LIGHT = "#8FC1DE"
NAVY = "#294D76"  # frozen TabPFN-3.5
CRIMSON = "#A12F2E"  # direct fine-tuning


# ---------------------------------------------------------------------------
# SVG primitives
# ---------------------------------------------------------------------------
def fmt(attrs: dict[str, object]) -> str:
    return " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in attrs.items())


def line(
    x1: float, y1: float, x2: float, y2: float, color: str = INK, w: float = 1.2, **attrs: object
) -> str:
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{color}" stroke-width="{w}" {fmt(attrs)}/>'
    )


def rect(x: float, y: float, w: float, h: float, fill: str, **attrs: object) -> str:
    box = f'x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"'
    return f'<rect {box} fill="{fill}" {fmt(attrs)}/>'


def poly(points: list[tuple[float, float]], **attrs: object) -> str:
    pts = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polygon points="{pts}" {fmt(attrs)}/>'


def path(d: str, color: str = INK, w: float = 1.6, fill: str = "none", **attrs: object) -> str:
    return f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{w}" {fmt(attrs)}/>'


def circle(cx: float, cy: float, r: float, fill: str, stroke: str = "none", w: float = 0.0) -> str:
    paint = f'fill="{fill}" stroke="{stroke}" stroke-width="{w}"'
    return f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" {paint}/>'


def diamond(cx: float, cy: float, r: float, fill: str, stroke: str = "none", w: float = 0.0) -> str:
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    return poly(pts, fill=fill, stroke=stroke, stroke_width=w, stroke_linejoin="round")


def text(
    x: float,
    y: float,
    s: str,
    cls: str = "label",
    anchor: str = "start",
    fill: str | None = None,
    halo: bool = False,
) -> str:
    styles: list[str] = []
    if fill:
        styles.append(f"fill:{fill}")
    if halo:
        styles.append("paint-order:stroke;stroke:#FFFFFF;stroke-width:3.5px;stroke-linejoin:round")
    st = f' style="{";".join(styles)}"' if styles else ""
    return f'<text x="{x:.2f}" y="{y:.2f}" class="{cls}" text-anchor="{anchor}"{st}>{s}</text>'


def arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = INK,
    w: float = 1.4,
    head: float = 6.0,
    **attrs: object,
) -> str:
    ang = math.atan2(y2 - y1, x2 - x1)
    bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
    px, py = -math.sin(ang) * head * 0.42, math.cos(ang) * head * 0.42
    return line(
        x1, y1, bx + 0.6 * math.cos(ang), by + 0.6 * math.sin(ang), color, w, **attrs
    ) + poly([(x2, y2), (bx + px, by + py), (bx - px, by - py)], fill=color)


def heading(x: float, y: float, letter: str, title: str) -> str:
    return text(x, y, letter, "letter") + text(x + 21, y, title, "head")


def square(cx: float, cy: float, r: float, fill: str, stroke: str = "none", w: float = 0.0) -> str:
    return rect(cx - r, cy - r, 2 * r, 2 * r, fill, stroke=stroke, stroke_width=w)


MARKERS = {"o": (circle, 4.6), "s": (square, 4.4), "D": (diamond, 5.4)}


def marker(kind: str, x: float, y: float, color: str, hollow: bool = False) -> str:
    draw, r = MARKERS[kind]
    return (
        draw(x, y, r - 0.5, "#FFFFFF", color, 1.8)
        if hollow
        else draw(x, y, r, color, "#FFFFFF", 0.9)
    )


def signed(v: float, digits: int = 0, unit: str = "") -> str:
    """Signed number with a true minus sign; an exact zero gets no sign."""
    return "0" if v == 0 else f"{v:+.{digits}f}{unit}".replace("-", "\u2212")


def r2(suffix: str = "") -> str:
    """Italic R with a superscript 2, as tspans."""
    return (
        '<tspan font-style="italic">R</tspan><tspan dy="-4" font-size="75%">2</tspan>'
        f'<tspan dy="4">{suffix or "&#8203;"}</tspan>'
    )


def y_axis(x0: float, pl: float, pt: float, pb: float, label: str) -> str:
    ym = (pt + pb) / 2
    return (
        line(pl, pt, pl, pb, INK, 1.1)
        + f'<text x="{x0 + 13:.2f}" y="{ym:.2f}" class="label" text-anchor="middle" '
        f'transform="rotate(-90 {x0 + 13:.2f} {ym:.2f})">{label}</text>'
    )


def x_axis(pl: float, pr: float, pb: float, ticks: list[tuple[float, str]], title: str = "") -> str:
    """Bottom axis line with (x, label) ticks and an optional centred title."""
    out = [line(pl, pb, pr, pb, INK, 1.1)]
    for x, label in ticks:
        out.append(line(x, pb, x, pb + 4, INK, 1.0))
        out.append(text(x, pb + 19, label, "tick", "middle"))
    if title:
        out.append(text((pl + pr) / 2, pb + 39, title, "label", "middle"))
    return "".join(out)


def polyline(points: list[tuple[float, float]], color: str, w: float = 2.1, **attrs: object) -> str:
    d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in points)
    return path(d, color, w, "none", stroke_linejoin="round", **attrs)


def molecule(smiles: str, cx: float, cy: float, px_per_angstrom: float, rotate: float = 0.0) -> str:
    """RDKit 2D depiction centred on (cx, cy); equal scales make molecules size-comparable."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DSVG(-1, -1)
    opts = d.drawOptions()
    opts.clearBackground = False
    opts.scalingFactor = px_per_angstrom
    opts.fixedFontSize = 14
    opts.bondLineWidth = 1.5
    opts.padding = 0.02
    opts.rotate = rotate
    opts.useBWAtomPalette()
    d.DrawMolecule(mol)
    d.FinishDrawing()
    body = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", d.GetDrawingText().strip(), flags=re.S)
    body = body.replace("#000000", INK)
    return (
        f'<g transform="translate({cx - d.Width() / 2:.2f} {cy - d.Height() / 2:.2f})">{body}</g>'
    )


def character(name: str, cx: float, bottom: float, h: float) -> str:
    """Brand character (path under brand/character, no suffix), h units tall, standing on bottom."""
    p = CHARACTER_DIR / f"{name}.svg"
    if not p.exists():
        bw, bh = h * 1.45, h * 0.72
        bx, by = cx - bw / 2, bottom - bh - 4
        return (
            f'<rect x="{bx:.2f}" y="{by:.2f}" width="{bw:.2f}" height="{bh:.2f}" rx="8" fill="{OMNI_TEAL}"/>'
            f'<text x="{cx:.2f}" y="{by + bh / 2 + 4.5:.2f}" text-anchor="middle" fill="#FFFFFF" font-size="14.5" font-weight="700">2D MPNN</text>'
        )
    svg = p.read_text(encoding="utf-8")
    view = re.search(r'viewBox="([^"]+)"', svg)
    if view is None:
        raise ValueError(f"no viewBox in {name}.svg")
    vw, vh = (float(v) for v in view.group(1).split()[2:])
    body = re.sub(r"^.*?<svg[^>]*>|</svg>\s*$|<title>.*?</title>", "", svg, flags=re.S)
    body = re.sub(r'\sid="[^"]*"', "", body)
    w = h * vw / vh
    return (
        f'<svg x="{cx - w / 2:.2f}" y="{bottom - h:.2f}" width="{w:.2f}" height="{h:.2f}" '
        f'viewBox="{view.group(1)}">{body}</svg>'
    )


# ---------------------------------------------------------------------------
# Document assembly and rendering
# ---------------------------------------------------------------------------
SVG_STYLE = f"""
  text {{ font-family: Arial, Helvetica, sans-serif; fill: {INK};
    font-variant-numeric: tabular-nums; }}
  .letter {{ font-size: 19.5px; font-weight: 700; }}
  .head {{ font-size: 16.4px; font-weight: 700; }}
  .stage {{ font-size: 14.8px; font-weight: 700; fill: {INK}; }}
  .labelb {{ font-size: 14.8px; font-weight: 700; }}
  .label {{ font-size: 14.8px; }}
  .tick {{ font-size: 14.5px; }}
  .small {{ font-size: 14.5px; fill: {MUTED}; }}
  .smallb {{ font-size: 14.5px; font-weight: 700; }}
"""


def document(body: str, height: float, width: float = W) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" '
        f'width="{width:g}" height="{height:g}">\n'
        f"<style>{SVG_STYLE}</style>\n"
        f'<rect width="{width:g}" height="{height:g}" fill="#FFFFFF"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def render(
    svg: str, svg_path: Path, width_mm: float, height_mm: float, export_tif: bool = True
) -> dict[str, Path]:
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path, tif_path = (
        svg_path.with_suffix(".pdf"),
        svg_path.with_suffix(".png"),
        svg_path.with_suffix(".tif"),
    )
    svg_path.write_text(svg, encoding="utf-8")
    if not Path(CHROME).exists():
        return {"svg": svg_path}
    size = f"width: {width_mm:.2f}mm; height: {height_mm:.2f}mm"
    html = (
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>'
        f"@page {{ size: {width_mm:.2f}mm {height_mm:.2f}mm; margin: 0; }}"
        f"html, body {{ margin: 0; {size}; overflow: hidden; background: #FFFFFF; }}"
        f"svg {{ {size}; display: block; }}"
        f"</style></head><body>{svg}</body></html>"
    )
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "fig.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            "600",
            "-singlefile",
            str(pdf_path),
            str(png_path.with_suffix("")),
        ],
        check=True,
    )
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        rgb.save(png_path, dpi=(600, 600), optimize=True)
        out = {"svg": svg_path, "pdf": pdf_path, "png": png_path}
        if export_tif:
            rgb.save(tif_path, compression="tiff_lzw", dpi=(600, 600))
            out["tif"] = tif_path
    return out


def export(name: str, body: str, height: float, width: float = W, export_tif: bool = True) -> None:
    """Write docs/paper/figures_v2/<name>.{svg,pdf,png[,tif]} at 170.5 mm per 1000 units."""
    width_mm, height_mm = WIDTH_MM * width / W, WIDTH_MM * height / W
    svg_path = OUT_DIR / f"{name}.svg"
    paths = render(document(body, height, width), svg_path, width_mm, height_mm, export_tif)
    if "png" in paths:
        with Image.open(paths["png"]) as im:
            print(
                f"{name}: {width_mm:.2f} x {height_mm:.2f} mm | {im.size[0]} x {im.size[1]} px | "
                f"{im.mode} | min={14.5 * PT_PER_UNIT:.2f} pt"
            )
    else:
        print(f"{name}: wrote {paths['svg']} ({width_mm:.2f} x {height_mm:.2f} mm)")
