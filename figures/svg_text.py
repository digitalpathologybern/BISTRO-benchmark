"""Editable SVG text for vector-editor import."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

def set_svg_arial(path):
    """Write explicit Arial text attributes for vector-editor import.

    Matplotlib's CSS font shorthand and fallback list are replaced by SVG
    presentation attributes. Text, positioning and artwork remain unchanged.
    Local previews may use the configured fallback if Arial is not installed.
    """
    namespaces = {
        '': 'http://www.w3.org/2000/svg',
        'xlink': 'http://www.w3.org/1999/xlink',
        'dc': 'http://purl.org/dc/elements/1.1/',
        'cc': 'http://creativecommons.org/ns#',
        'rdf': 'http://www.w3.org/1999/02/22-rdf-syntax-ns#',
    }
    for prefix, uri in namespaces.items():
        ET.register_namespace(prefix, uri)
    tree = ET.parse(path)
    for node in tree.getroot().iter():
        if node.tag not in {f'{{{namespaces[""]}}}text', f'{{{namespaces[""]}}}tspan'}:
            continue
        styles = dict(part.strip().split(':', 1) for part in node.get('style', '').split(';') if part.strip())
        styles = {key: value.strip() for key, value in styles.items()}
        if 'font' in styles:
            match = re.fullmatch(r'((?:(?:normal|italic|oblique|bold|[1-9]00)\s+)*)([\d.]+(?:px|pt))\s+.+', styles.pop('font'))
            if match is None:
                raise ValueError('Unsupported SVG font shorthand')
            node.set('font-size', match[2])
            node.set('font-weight', '400')
            for token in match[1].split():
                if token in {'italic', 'oblique'}:
                    node.set('font-style', token)
                elif token != 'normal':
                    node.set('font-weight', token)
        for key in ['font-size', 'font-weight', 'font-style']:
            if key in styles:
                node.set(key, styles.pop(key))
        styles.pop('font-family', None)
        node.set('font-family', 'Arial')
        if styles:
            node.set('style', '; '.join(f'{key}: {value}' for key, value in styles.items()))
        else:
            node.attrib.pop('style', None)
    tree.write(path, encoding='utf-8', xml_declaration=True)



def save_figure(figure, path, **kwargs):
    """Save a figure and give SVG text explicit Arial attributes."""
    figure.savefig(path, **kwargs)
    if Path(path).suffix.lower() == ".svg":
        set_svg_arial(path)
