#!/usr/bin/env python
"""
The LaTeX of the supplementary table of the 100 add-on targets, from supp_table_custom_genes.csv.

One row per target: name, type, total count over all cells on the breast, ovarian and cervical
slides (with the quality-control threshold of each slide in the column head and "removed" after the
count where quality control removed the target), the cell group of the 10x marker table of the
ovarian dataset, and the Hallmark gene sets and 3CA metaprograms that contain the target. The rows
are split over several pages of identical columns; the caption of the continuation pages is kept out
of the list of tables. The output compiles with the preamble of the Supplementary Information
(sn-jnl class, booktabs, array; no extra package).

Usage:

    python make_supp_table.py --table <folder with supp_table_custom_genes.csv> --out <file.tex>
        [--rows-per-page 19,17,23,22,19]
"""
import argparse
import math
import re

import pandas as pd

SLIDES = ["breast", "ovarian", "cervical"]
CAPTION = "The 100 custom add-on targets of the Xenium Prime 5K panel"
LABEL = "supptab:addon"
NOTE_CONTENT = (
    "For each target: its type (human gene, human papillomavirus (HPV) 16 or 18 probe, single-nucleotide "
    "variant allele probe); its total count across all cells, the quality-control threshold and whether it was "
    "retained on each of the 5,000-plex breast, ovarian and cervical slides; for the 35 add-on genes listed in "
    "the cell-type marker table that 10x Genomics provides with the ovarian dataset, the cell group they mark; "
    "and the Hallmark gene sets and Curated Cancer Cell Atlas (3CA) metaprograms of the pathway analysis that "
    "contain it.")
# Column widths in cm; with a column separation of 4 pt they fill the text width of 16.4 cm.
WIDTHS = [1.85, 1.7, 1.15, 1.15, 1.15, 1.85, 2.15, 3.4]
SEP_CM = 2 * 4 / 72.27 * 2.54  # space between two columns

UPPER = {"EMT", "MHC", "II", "HEV", "CAF", "MYC", "HSP", "PDAC", "HMG", "MES", "NF", "KB", "CD4", "CD8", "T", "B",
         "TNFA", "NFKB", "KRAS", "UV", "DN", "UP", "IL2", "STAT5", "IL6", "JAK", "STAT3", "MTORC1", "E2F", "G2M",
         "TGF", "PI3K", "AKT", "MTOR", "P53", "DNA", "V1", "V2", "ROS", "NK"}
CELL_TYPES = ["CD8_T_CELLS", "CD4_T_CELLS", "B_CELLS", "FIBROBLASTS", "ENDOTHELIAL", "EPITHELIAL", "MACROPHAGES"]


def tex(s):
    """Escape the characters of a plain string that LaTeX treats specially."""
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("$", r"\$"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s.replace("_", r"\_\allowbreak{}")


def words(tokens):
    """Sentence case with known acronyms kept, and the usual compounds joined."""
    out = [t if t in UPPER else t.lower() for t in tokens]
    s = " ".join(out)
    s = re.sub(r"\b(epi|endo|mac)\s?(\d+)", lambda m: m.group(1).capitalize() + m.group(2), s)
    s = re.sub(r"\b(CAF|HEV) (\d+)", r"\1\2", s)
    s = re.sub(r" (like|related|rich|associated)\b", r"-\1", s)
    s = s.replace("NF KB", "NF-kB").replace("MHC II", "MHC-II").replace("T reg", "Treg").replace("cylce", "cycle")
    return s


def hallmark_name(name):
    s = words(name.strip().removeprefix("HALLMARK_").split("_"))
    return s[0].upper() + s[1:]


def cca3_name(name):
    name = name.strip()
    m = re.match(r"GAVISH_3CA_MALIGNANT_METAPROGRAM_(\d+)_(.*)", name)
    if m:
        return f"MP{m.group(1)} " + words(m.group(2).split("_"))
    rest = name.removeprefix("GAVISH_3CA_METAPROGRAM_")
    for ct in CELL_TYPES:
        if rest.startswith(ct + "_"):
            head = words(ct.split("_"))
            return head[0].upper() + head[1:] + ", " + words(rest[len(ct) + 1:].split("_"))
    s = words(rest.split("_"))
    return s[0].upper() + s[1:]


def sets(value, fmt):
    if not isinstance(value, str) or not value.strip():
        return ""
    names = sorted({fmt(v) for v in value.split(";") if v.strip()}, key=str.lower)
    return "; ".join(tex(n) for n in names)


TYPE_LABEL = {"human gene": "Human gene", "SNV allele probe": "SNV allele probe"}
TYPE_ORDER = {"human gene": 0, "HPV16 or HPV18 probe": 1, "SNV allele probe": 2}


def type_label(row):
    if row["type"] == "HPV16 or HPV18 probe":
        return row["target"].split("-")[0] + " probe"
    return TYPE_LABEL[row["type"]]


def count_cell(row, slide):
    c = f"{int(row[f'total_{slide}']):,}"
    return c if bool(row[f"retained_{slide}"]) else c + ", removed"


def head(thresholds):
    """Two head rows: the three count columns under one spanning head, the threshold of each slide below."""
    span = sum(WIDTHS[2:5]) + 2 * SEP_CM
    first = ["Target", "Type",
             r"\multicolumn{3}{>{\raggedright\arraybackslash}p{%.2fcm}}{Total count over all cells "
             r"(quality-control threshold)}" % span,
             "Cell group in the ovarian marker table", "Hallmark gene sets", "3CA metaprograms"]
    second = ["", ""] + [f"{s.capitalize()} ({thresholds[s]:.1f})" for s in SLIDES] + ["", "", ""]
    return " & ".join(first) + r" \\" + "\n" + " & ".join(second) + r" \\"


def table_block(rows, thresholds, first, last, notes, page):
    spec = "@{}" + "".join(r">{\raggedright\arraybackslash}p{%.2fcm}" % w for w in WIDTHS) + "@{}"
    out = [r"\begin{table}[p]"]
    if first:
        out.append(r"\caption{%s}\label{%s}" % (CAPTION, LABEL))
    else:
        # same number as the first page, no entry in the list of tables, its own link anchor
        out += [r"\expandafter\let\expandafter\addcontentsline\csname @gobblethree\endcsname",
                r"\def\theHtable{addon.continued.%d}" % page,
                r"\addtocounter{table}{-1}",
                r"\caption{%s (continued)}" % CAPTION]
    out += [r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.2}",
            r"\begin{tabular}{%s}" % spec, r"\toprule", head(thresholds), r"\midrule"]
    out += rows
    out += [r"\botrule", r"\end{tabular}"]
    if last:
        out += [r"\footnotetext{%s}" % n for n in notes]
    else:
        out.append(r"\footnotetext{Continued on the next page.}")
    out.append(r"\end{table}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help="folder with supp_table_custom_genes.csv")
    ap.add_argument("--out", required=True, help="output .tex file")
    ap.add_argument("--rows-per-page", default="19,17,23,22,19", help="rows of each page, comma separated")
    args = ap.parse_args()

    t = pd.read_csv(f"{args.table}/supp_table_custom_genes.csv")
    assert len(t) == 100 and t.target.is_unique
    thresholds = {s: float(t[f"threshold_{s}"].iloc[0]) for s in SLIDES}
    for s in SLIDES:
        assert t[f"threshold_{s}"].nunique() == 1
        # the retained flag agrees with the threshold
        assert ((t[f"total_{s}"] >= t[f"threshold_{s}"]) == t[f"retained_{s}"]).all(), s
    t = t.assign(_o=t.type.map(TYPE_ORDER), _n=t.target.str.lower()).sort_values(["_o", "_n"])

    rows = []
    for _, r in t.iterrows():
        group = r["ovarian_cell_group"] if isinstance(r["ovarian_cell_group"], str) else ""
        cells = [tex(r["target"]), type_label(r)] + [count_cell(r, s) for s in SLIDES]
        cells += [tex(group), sets(r["hallmark_sets"], hallmark_name), sets(r["cca3_sets"], cca3_name)]
        rows.append(" & ".join(cells) + r" \\")

    ens = t[t.gene_sets_matched_by.fillna("").str.startswith("Ensembl")]
    ens_note = ""
    if len(ens):
        syms = [re.search(r"MSigDB symbol (\S+?)\)", v).group(1) for v in ens.gene_sets_matched_by]
        names = list(ens.target)
        join = (lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0])
        ens_note = (f" {join(names)} are matched to the gene sets through their Ensembl identifiers "
                    f"(MSigDB symbols {join(syms)}).")
    notes = [NOTE_CONTENT,
             "Targets are ordered by type and then by name, as named in the panel file. The quality-control "
             "threshold of each slide, in total counts, is given in the column head; a count followed by "
             "``removed'' marks a target that quality control removed on that slide. Gene-set names are the MSigDB names without the prefixes "
             r"HALLMARK\_ and GAVISH\_3CA\_; MP, malignant metaprogram." + ens_note
             + " An empty cell means that the target is not listed. SNV, single-nucleotide variant."]

    sizes = [int(x) for x in args.rows_per_page.split(",")]
    assert sum(sizes) == len(rows), (sum(sizes), len(rows))
    out, start = [], 0
    for i, n in enumerate(sizes):
        out += table_block(rows[start:start + n], thresholds, i == 0, i == len(sizes) - 1, notes, i + 1)
        out.append("")
        start += n
    with open(args.out, "w") as fh:
        fh.write("\n".join(out))
    print(f"written: {args.out} ({len(rows)} rows on {len(sizes)} pages)")


if __name__ == "__main__":
    main()
