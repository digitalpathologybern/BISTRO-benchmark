#!/usr/bin/env python
"""
Supplementary Figure 14 as one page: panels a to d (supp_fig14_AD, written by figure_tma.py)
above panels e to g (supp_figure14EFG, written by batch_effect_figures.py), both at their own
size, left-aligned, with a gap between them. Nothing is redrawn or scaled.

  SVG  the two SVG files nested in one SVG (ids prefixed per part, so that none collides);
       the text stays text, with the attributes the parts carry.
  PDF  the two PDF pages placed on one page by pdflatex (vector, fonts as embedded in the parts).
  PNG  the PDF page rendered at 300 dpi by pdftoppm.

Usage:
  python supp_figure14_page.py --folder <figures output>/supp-figure14 [--gap-mm 3] [--stem supp_fig14]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

PARTS = ("supp_fig14_AD", "supp_figure14EFG")
SVG_NS = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
NAMESPACES = {"": SVG_NS, "xlink": XLINK, "dc": "http://purl.org/dc/elements/1.1/",
              "cc": "http://creativecommons.org/ns#", "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#"}
PT_PER_MM = 72 / 25.4


def svg_size(root):
    """Width and height of an SVG in pt (the unit matplotlib writes)."""
    def pt(value):
        number = float(re.match(r"[\d.]+", value).group())
        return number if value.endswith("pt") or re.fullmatch(r"[\d.]+", value) else None
    w, h = pt(root.get("width")), pt(root.get("height"))
    if w is None or h is None:
        sys.exit(f"SVG size not in pt: {root.get('width')} x {root.get('height')}")
    return w, h


def prefix_ids(root, prefix):
    """Prefix every id of a part and every reference to it (href, url(#...))."""
    ids = {node.get("id") for node in root.iter() if node.get("id")}
    url = re.compile(r"url\(#([^)]+)\)")
    for node in root.iter():
        if node.get("id"):
            node.set("id", prefix + node.get("id"))
        for key, value in list(node.attrib.items()):
            if key in ("href", f"{{{XLINK}}}href") and value.startswith("#") and value[1:] in ids:
                node.set(key, "#" + prefix + value[1:])
            elif "url(#" in value:
                node.set(key, url.sub(lambda m: f"url(#{prefix}{m.group(1)})" if m.group(1) in ids else m.group(0),
                                      value))


def page_svg(parts, out, gap_pt):
    for prefix, uri in NAMESPACES.items():
        ET.register_namespace(prefix, uri)
    roots = [ET.parse(p).getroot() for p in parts]
    sizes = [svg_size(r) for r in roots]
    width = max(w for w, _ in sizes)
    height = sum(h for _, h in sizes) + gap_pt * (len(parts) - 1)
    page = ET.Element(f"{{{SVG_NS}}}svg", {"width": f"{width:.4f}pt", "height": f"{height:.4f}pt",
                                            "viewBox": f"0 0 {width:.4f} {height:.4f}", "version": "1.1"})
    ET.SubElement(page, f"{{{SVG_NS}}}rect", {"x": "0", "y": "0", "width": f"{width:.4f}",
                                              "height": f"{height:.4f}", "fill": "#ffffff"})
    y = 0.0
    for k, (root, (w, h)) in enumerate(zip(roots, sizes)):
        prefix_ids(root, f"part{k + 1}_")
        nested = ET.SubElement(page, f"{{{SVG_NS}}}svg", {"x": "0", "y": f"{y:.4f}", "width": f"{w:.4f}",
                                                          "height": f"{h:.4f}", "viewBox": root.get("viewBox")})
        for child in list(root):
            if child.tag.endswith("metadata"):
                continue
            nested.append(child)
        y += h + gap_pt
    ET.ElementTree(page).write(out, encoding="utf-8", xml_declaration=True)
    return width, height


def page_pdf(parts, out, gap_pt):
    """One page with the PDF parts stacked, through pdflatex (picture environment, 1 bp units)."""
    sizes = []
    for p in parts:
        info = subprocess.run(["pdfinfo", p], capture_output=True, text=True, check=True).stdout
        w, h = map(float, re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info).groups())
        sizes.append((w, h))
    width = max(w for w, _ in sizes)
    height = sum(h for _, h in sizes) + gap_pt * (len(parts) - 1)
    with tempfile.TemporaryDirectory() as tmp:
        lines = [r"\documentclass{article}",
                 rf"\usepackage[paperwidth={width:.4f}bp,paperheight={height:.4f}bp,margin=0pt]{{geometry}}",
                 r"\usepackage{graphicx}", r"\pagestyle{empty}", r"\setlength{\unitlength}{1bp}",
                 r"\setlength{\parindent}{0pt}", r"\begin{document}", r"\noindent",
                 rf"\begin{{picture}}({width:.4f},{height:.4f})"]
        top = height
        for k, (p, (w, h)) in enumerate(zip(parts, sizes)):
            shutil.copy(p, os.path.join(tmp, f"part{k + 1}.pdf"))
            top -= h
            lines.append(rf"\put(0,{top:.4f}){{\includegraphics{{part{k + 1}.pdf}}}}")
            top -= gap_pt
        lines += [r"\end{picture}", r"\end{document}"]
        with open(os.path.join(tmp, "page.tex"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "page.tex"], cwd=tmp,
                             capture_output=True, text=True)
        if run.returncode != 0:
            sys.exit("pdflatex failed:\n" + run.stdout[-2000:])
        shutil.copy(os.path.join(tmp, "page.pdf"), out)
    return width, height


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True, help="supp-figure14 folder with the two parts")
    ap.add_argument("--gap-mm", type=float, default=3.0, help="space between the two parts")
    ap.add_argument("--stem", default="supp_fig14")
    args = ap.parse_args()
    gap = args.gap_mm * PT_PER_MM
    for ext in ("svg", "pdf"):
        missing = [p for p in PARTS if not os.path.isfile(os.path.join(args.folder, f"{p}.{ext}"))]
        if missing:
            sys.exit(f"missing parts: {missing} ({ext})")
    stem = os.path.join(args.folder, args.stem)
    w, h = page_svg([os.path.join(args.folder, f"{p}.svg") for p in PARTS], stem + ".svg", gap)
    print(f"svg: {stem}.svg, {w / PT_PER_MM:.1f} x {h / PT_PER_MM:.1f} mm")
    w, h = page_pdf([os.path.join(args.folder, f"{p}.pdf") for p in PARTS], stem + ".pdf", gap)
    print(f"pdf: {stem}.pdf, {w / PT_PER_MM:.1f} x {h / PT_PER_MM:.1f} mm")
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", stem + ".pdf", stem], check=True)
    print(f"png: {stem}.png (300 dpi, from the PDF)")
    for p in PARTS:
        print(f"part: {os.path.join(args.folder, p)} (modified {os.path.getmtime(os.path.join(args.folder, p + '.pdf')):.0f})")


if __name__ == "__main__":
    main()
