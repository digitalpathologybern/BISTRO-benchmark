#!/usr/bin/env python
"""
Numerical check of the colours of plot_custom_genes.py under colour-vision deficiency.

For every pair of colours, the distance in OKLab (x 100) with normal vision and the smallest
distance under simulated protanopia, deuteranopia and tritanopia (Machado, Oliveira and
Fernandes 2009, severity 1). Targets: at least 15 with normal vision and at least 8 under
simulation.

Panels a and b: the three target types, the cloud of predesigned genes and the colour of the
targets removed by QC must be told apart by colour, so every pair has to meet the targets; the
removed targets must also stand out from the shading of the range below the QC threshold, on
which they are drawn. Panel c: the eleven normalizations keep the method
colours of the HVG figures of the paper, which eleven hues cannot meet for every pair; identity
there is carried by the marker as well, so the check lists the pairs below the targets and
requires that the two methods of each such pair differ in marker or in fill.

    python check_palette.py
"""

import itertools

import numpy as np

import plot_custom_genes as P

CVD = {
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])
NORMAL_TARGET, CVD_TARGET = 15, 8


def linear(hex_colour):
    c = np.array([int(hex_colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def distance(a, b, matrix=None):
    la, lb = linear(a), linear(b)
    if matrix is not None:
        la, lb = np.clip(matrix @ la, 0, 1), np.clip(matrix @ lb, 0, 1)
    return 100 * float(np.linalg.norm(M2 @ np.cbrt(M1 @ la) - M2 @ np.cbrt(M1 @ lb)))


def pairs_below(palette):
    """Every pair of the palette with its two distances, and those below a target."""
    rows = []
    for (ka, ca), (kb, cb) in itertools.combinations(palette.items(), 2):
        normal = distance(ca, cb)
        cvd = min(distance(ca, cb, m) for m in CVD.values())
        rows.append((ka, kb, normal, cvd, normal < NORMAL_TARGET or cvd < CVD_TARGET))
    return rows


def main():
    # Panels a and b: colour alone has to separate every pair.
    types = {label: colour for label, (colour, _, _) in P.TYPE_STYLE.items()}
    types["predesigned genes (cloud)"] = P.CLOUD
    types["removed by QC"] = P.REMOVED
    rows = pairs_below(types)
    shade = (P.REMOVED, P.SHADE)
    rows.append(("removed by QC", "shading below the threshold", distance(*shade),
                 min(distance(*shade, m) for m in CVD.values()),
                 distance(*shade) < NORMAL_TARGET or min(distance(*shade, m) for m in CVD.values()) < CVD_TARGET))
    ok = True
    for ka, kb, normal, cvd, below in rows:
        if below:
            ok = False
            print(f"  below target: {ka} / {kb}: normal {normal:.1f}, simulated {cvd:.1f}")
    print(f"panels a and b: {len(types) + 1} colours, worst pair normal {min(r[2] for r in rows):.1f}, "
          f"simulated {min(r[3] for r in rows):.1f}: {'pass' if ok else 'FAIL'}")

    # Panel c: colour and marker together.
    colours = {layer: colour for layer, colour, _, _ in P.METHODS}
    shape = {layer: (marker, filled) for layer, _, marker, filled in P.METHODS}
    unique = len(set(shape.values())) == len(shape)
    rows = pairs_below(colours)
    close = [r for r in rows if r[4]]
    same_shape = [(ka, kb) for ka, kb, *_ in close if shape[ka] == shape[kb]]
    for ka, kb, normal, cvd, _ in close:
        print(f"  colour below target, told apart by marker: {ka} {shape[ka]} / {kb} {shape[kb]}: "
              f"normal {normal:.1f}, simulated {cvd:.1f}")
    ok_c = unique and not same_shape
    print(f"panel c: {len(colours)} methods, {len(close)} of {len(rows)} colour pairs below the targets, "
          f"every method with its own marker and fill: {unique}: {'pass' if ok_c else 'FAIL'}")
    raise SystemExit(0 if ok and ok_c else 1)


if __name__ == "__main__":
    main()
