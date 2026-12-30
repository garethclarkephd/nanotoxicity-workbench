"""Report WCAG contrast ratios for the colours used in the project's SVG figures.

Checklist item 7.6 asks whether the visual abstract meets WCAG AA. A script cannot
decide which colour sits on which background, so this one does the arithmetic and
narrows the field: it lists every colour in the file, computes the contrast ratio
of each foreground candidate against each background candidate, and flags the pairs
that would fail AA if they are ever placed together.

    uv run python scripts/review/svg_contrast.py assets/visual_abstract.svg
    uv run python scripts/review/svg_contrast.py assets/*.svg --threshold 4.5 --json

Backgrounds default to the colours used by the largest shapes plus white and black;
pass --background to name them explicitly.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
NAMED = {
    "white": "#ffffff",
    "black": "#000000",
    "none": None,
    "transparent": None,
}
# WCAG 2.1 thresholds.
AA_NORMAL, AA_LARGE, AAA_NORMAL = 4.5, 3.0, 7.0


def normalise(colour: str) -> str | None:
    colour = colour.strip().lower()
    if colour in NAMED:
        return NAMED[colour]
    if not colour.startswith("#"):
        return None
    digits = colour[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    if len(digits) != 6:
        return None
    return "#" + digits


def relative_luminance(hex_colour: str) -> float:
    r, g, b = (int(hex_colour[i : i + 2], 16) / 255.0 for i in (1, 3, 5))

    def channel(value: float) -> float:
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(a: str, b: str) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    lighter, darker = max(la, lb), min(la, lb)
    return (lighter + 0.05) / (darker + 0.05)


def colours_in(svg: str) -> Counter:
    found: Counter = Counter()
    for match in HEX_RE.finditer(svg):
        colour = normalise(match.group(0))
        if colour:
            found[colour] += 1
    for match in re.finditer(r"(?:fill|stroke|stop-color)=[\"']([^\"']+)[\"']", svg):
        colour = normalise(match.group(1))
        if colour:
            found[colour] += 1
    return found


def background_candidates(svg: str, limit: int = 4) -> list[str]:
    """Fills of the largest rectangles: the page and card backgrounds text actually sits on."""
    areas: dict[str, float] = {}
    for match in re.finditer(r"<rect\b[^>]*>", svg):
        tag = match.group(0)
        width = re.search(r"\bwidth=[\"']([\d.]+)", tag)
        height = re.search(r"\bheight=[\"']([\d.]+)", tag)
        fill = re.search(r"\bfill=[\"']([^\"']+)[\"']", tag)
        if not (width and height and fill):
            continue
        colour = normalise(fill.group(1))
        if not colour:
            continue
        areas[colour] = max(areas.get(colour, 0.0), float(width.group(1)) * float(height.group(1)))
    ranked = sorted(areas.items(), key=lambda kv: kv[1], reverse=True)
    return [colour for colour, _area in ranked[:limit]]


def text_colours(svg: str) -> set[str]:
    """Colours that appear on <text> elements, which is where AA actually bites."""
    out: set[str] = set()
    for match in re.finditer(r"<text\b[^>]*>", svg):
        tag = match.group(0)
        for attr in re.finditer(r"(?:fill|stroke)=[\"']([^\"']+)[\"']", tag):
            colour = normalise(attr.group(1))
            if colour:
                out.add(colour)
        style = re.search(r"style=[\"']([^\"']+)[\"']", tag)
        if style:
            for attr in re.finditer(r"fill:\s*([^;\"']+)", style.group(1)):
                colour = normalise(attr.group(1))
                if colour:
                    out.add(colour)
    return out


def analyse(path: Path, backgrounds: list[str], threshold: float) -> dict:
    svg = path.read_text(encoding="utf-8", errors="replace")
    counts = colours_in(svg)
    texts = text_colours(svg)
    if not backgrounds:
        backgrounds = background_candidates(svg)
        if not backgrounds:
            backgrounds = [c for c, _ in counts.most_common(3)]
    rows = []
    for fg in sorted(counts):
        for bg in backgrounds:
            if fg == bg:
                continue
            ratio = contrast(fg, bg)
            rows.append(
                {
                    "foreground": fg,
                    "background": bg,
                    "ratio": round(ratio, 2),
                    "on_text_element": fg in texts,
                    "aa_normal": ratio >= AA_NORMAL,
                    "aa_large": ratio >= AA_LARGE,
                    "aaa": ratio >= AAA_NORMAL,
                }
            )
    failing_text = [r for r in rows if r["on_text_element"] and r["ratio"] < threshold]
    return {
        "file": path.as_posix(),
        "distinct_colours": len(counts),
        "colour_counts": dict(counts.most_common()),
        "text_colours": sorted(texts),
        "backgrounds_considered": backgrounds,
        "pairs": rows,
        "text_pairs_below_threshold": failing_text,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--background", action="append", default=[], metavar="HEX")
    parser.add_argument("--threshold", type=float, default=AA_NORMAL)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    backgrounds = [c for c in (normalise(b) for b in args.background) if c]
    reports = []
    worst = 0
    for raw in args.paths:
        for path in sorted(Path().glob(str(raw))) if any(ch in str(raw) for ch in "*?") else [raw]:
            if not path.is_file():
                print(f"skipping {path}: not a file")
                continue
            report = analyse(path, backgrounds, args.threshold)
            reports.append(report)
            worst += len(report["text_pairs_below_threshold"])

    if args.json:
        print(json.dumps(reports, indent=2))
        return 1 if worst else 0

    for report in reports:
        print(f"\n{report['file']}: {report['distinct_colours']} distinct colours")
        print(f"  colours on <text>: {', '.join(report['text_colours']) or 'none found'}")
        print(f"  backgrounds considered: {', '.join(report['backgrounds_considered'])}")
        failing = report["text_pairs_below_threshold"]
        if failing:
            print(f"  {len(failing)} text/background pair(s) below {args.threshold}:1 —")
            for row in sorted(failing, key=lambda r: r["ratio"]):
                print(
                    f"    {row['foreground']} on {row['background']}: {row['ratio']}:1"
                    f"  (AA large text: {'ok' if row['aa_large'] else 'fails'})"
                )
        else:
            print(f"  every text colour clears {args.threshold}:1 on every candidate background")
        print("  full pair table (text colours only):")
        for row in sorted(
            (r for r in report["pairs"] if r["on_text_element"]), key=lambda r: r["ratio"]
        ):
            verdict = (
                "AAA"
                if row["aaa"]
                else ("AA" if row["aa_normal"] else ("AA-large" if row["aa_large"] else "FAIL"))
            )
            print(f"    {row['foreground']} on {row['background']}: {row['ratio']:>5}:1  {verdict}")
    print(
        "\nA pair only matters if those two colours actually touch in the figure — open the SVG "
        "and confirm before acting on a FAIL."
    )
    return 1 if worst else 0


if __name__ == "__main__":
    raise SystemExit(main())
