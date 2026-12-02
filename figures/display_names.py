"""Names of the benchmark slides and of the normalization methods as every figure prints them.

Slide names are the dataset labels of Figure 1C, followed by the slide of the dataset where it
has several. Import this module instead of defining names in a figure script.
"""

# (run folder, name printed in the figures, platform), in the order of Figure 1C.
SLIDES = [
    ("CosMx-LiverNormal-1k", "HealthyLiver-1k", "CosMx"),
    ("CosMx-LiverCancer-1k", "CancerLiver-1k", "CosMx"),
    ("CosMx-PrefrontalCortex-6k", "PrefrontalCortex-6k", "CosMx"),
    ("CosMx-NormalPancreas-18k", "NormalPancreas-18k", "CosMx"),
    ("CosMx-Colon-18k-11", "CancerColon-18k-11", "CosMx"),
    ("CosMx-Colon-18k-12", "CancerColon-18k-12", "CosMx"),
    ("CosMx-Colon-18k-21", "CancerColon-18k-21", "CosMx"),
    ("CosMx-Colon-18k-22", "CancerColon-18k-22", "CosMx"),
    ("CosMx-Colon-18k-23", "CancerColon-18k-23", "CosMx"),
    ("CosMx-Colon-18k-24", "CancerColon-18k-24", "CosMx"),
    ("Xenium-BreastCancer-300-S1R1", "BreastCancer-300-S1R1", "Xenium"),
    ("Xenium-BreastCancer-300-S1R2", "BreastCancer-300-S1R2", "Xenium"),
    ("Xenium-BreastCancer-300-S2", "BreastCancer-300-S2", "Xenium"),
    ("Xenium-Colon-300", "HealthyColon-300", "Xenium"),
    ("Xenium-BreastCancer-5K", "BreastCancer-5k", "Xenium"),
    ("Xenium-OvarianCancer-5K", "CancerOvarian-5k", "Xenium"),
    ("Xenium-CervicalCancer-5K", "CancerCervical-5k", "Xenium"),
    ("MERFISH-LiverCancer-500-P1", "CancerLiver-500", "MERSCOPE"),
    ("MERFISH-ColonCancer-500-P1", "CancerColon-500", "MERSCOPE"),
    ("MERFISH-LungCancer-500-P1", "CancerLung-500", "MERSCOPE"),
    ("MERFISH-Brain-1K", "Brain-1k", "MERSCOPE"),
]
RUNS = [run for run, _, _ in SLIDES]
SLIDE_NAME = {run: name for run, name, _ in SLIDES}
SLIDE_PLATFORM = {run: platform for run, _, platform in SLIDES}
SLIDE_ORDER = {run: i for i, run in enumerate(RUNS)}
PLATFORMS = ["CosMx", "Xenium", "MERSCOPE"]
PLATFORM_COLORS = {"CosMx": "#32866C", "Xenium": "#387DAA", "MERSCOPE": "#C67836"}
TMA_NAME = "in-house CRC TMA"

# Other keys under which the same slides appear in tables and annotation files.
_ALIASES = {
    "CosMx-PrefrontallCortex-6k": "CosMx-PrefrontalCortex-6k",
    "NormalLiver": "CosMx-LiverNormal-1k", "LiverCancer": "CosMx-LiverCancer-1k",
    "NormalPrefrontalCortex-6k": "CosMx-PrefrontalCortex-6k", "NormalPancreas-18k": "CosMx-NormalPancreas-18k",
    "ColonCancer-18k-11": "CosMx-Colon-18k-11", "ColonCancer-18k-12": "CosMx-Colon-18k-12",
    "ColonCancer-18k-21": "CosMx-Colon-18k-21", "ColonCancer-18k-22": "CosMx-Colon-18k-22",
    "ColonCancer-18k-23": "CosMx-Colon-18k-23", "ColonCancer-18k-24": "CosMx-Colon-18k-24",
    "CancerBreastS1R1": "Xenium-BreastCancer-300-S1R1", "CancerBreastS1R2": "Xenium-BreastCancer-300-S1R2",
    "CancerBreastS2": "Xenium-BreastCancer-300-S2", "HealthyColon-300": "Xenium-Colon-300",
    "CancerBreast-5k": "Xenium-BreastCancer-5K", "CancerOvarian-5k": "Xenium-OvarianCancer-5K",
    "CancerCervical-5k": "Xenium-CervicalCancer-5K", "LiverCancer-500-P1": "MERFISH-LiverCancer-500-P1",
    "ColonCancer-500-P1": "MERFISH-ColonCancer-500-P1", "LungCancer-500-P1": "MERFISH-LungCancer-500-P1",
    "HealthyBrain-1k": "MERFISH-Brain-1K",
}


def run_of(key):
    """Run folder of a slide given under any of its keys."""
    if key in SLIDE_NAME:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    raise KeyError(f"unknown slide key: {key!r}")


def slide_name(key):
    """Name of a slide as the figures print it."""
    return SLIDE_NAME[run_of(key)]


def platform_of(key):
    return SLIDE_PLATFORM[run_of(key)]


# Normalization layers: key in the pipeline output, name printed in the figures, in display order.
METHODS = [
    ("none", "Raw counts"), ("cpm", "CPM"), ("cp10k", "CP10K"), ("cp100", "CP100"), ("tmm", "TMM"),
    ("deseq2", "DESeq2"), ("scran", "scran"), ("areaNorm", "Area"), ("scTransform", "scTransform"),
    ("spanorm-logpac", "SpaNorm-logpac"), ("spanorm-pearson", "SpaNorm-pearson"),
]
METHOD_KEYS = [key for key, _ in METHODS]
METHOD_NAME = dict(METHODS)
_METHOD_ALIASES = {"raw": "none", "areanorm": "areaNorm", "area": "areaNorm", "sctransform": "scTransform",
                   "sctransformv2": "scTransform", "spanormlog": "spanorm-logpac", "spanorm_logpac": "spanorm-logpac",
                   "spanormpearson": "spanorm-pearson", "spanorm_pearson": "spanorm-pearson"}


def method_name(key):
    """Name of a normalization layer as the figures print it."""
    if key in METHOD_NAME:
        return METHOD_NAME[key]
    low = str(key).lower()
    for k in METHOD_KEYS:
        if k.lower() == low:
            return METHOD_NAME[k]
    if low in _METHOD_ALIASES:
        return METHOD_NAME[_METHOD_ALIASES[low]]
    raise KeyError(f"unknown normalization layer: {key!r}")


# Tissue regions delineated by a pathologist (Xenium slides and CosMx colorectal slides): one colour
# per region name in every figure, and one label for the cells outside every region.
REGION_COLOURS = {
    # Xenium
    "Invasive Tumour": "#D62728", "Non-Invasive Tumour": "#FF7F0E", "Stroma/Fibrotic": "#2CA02C",
    "Inflammation": "#9467BD", "Necrosis": "#8C564B", "Fat": "#E6A500", "Normal Epithelium": "#1F77B4",
    "Normal ducts": "#17BECF", "Blood": "#F2007B", "Other": "#545454", "Lymphoid aggregates": "#6B004F",
    "Submucosa": "#8E7B01", "Tunica propria": "#00ACC6", "Serosa": "#FF7ED1",
    # CosMx colorectal: one hue per label family
    "CRC": "#D62728", "CRC1": "#A50F15", "CRC2": "#FB6A4A",
    "TVA": "#6A51A3", "TVA1": "#6A51A3", "TVA2": "#9E9AC8", "TVA3": "#3F007D",
    "REF": "#2CA02C", "RT": "#FF7F0E", "RT1": "#FF7F0E", "RT2": "#FDAE6B", "RT3": "#A63603",
    "RC": "#17BECF", "BV": "#8C564B", "LI": "#1F77B4",
    "TC": "#BCBD22", "T1C": "#BCBD22", "T2C": "#8E7B01", "T1T2": "#E377C2", "T2T3": "#F7B6D2",
}
OUTSIDE_REGIONS = "Outside the regions"
OUTSIDE_REGIONS_COLOUR = "#D9D9D9"


def region_colour(name):
    """Colour of a pathologist region (or of the cells outside every region)."""
    if name == OUTSIDE_REGIONS:
        return OUTSIDE_REGIONS_COLOUR
    return REGION_COLOURS[name]
