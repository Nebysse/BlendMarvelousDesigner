# SPDX-License-Identifier: GPL-3.0-or-later
"""Full-size SVG cut sheets in the pattern's original millimetre layout."""
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from . import allowance, extend, spec as S


def _mm(value):
    if not math.isfinite(value):
        raise ValueError("纸样尺寸超出 SVG 的计算范围")
    return f'{value:.8f}'.rstrip('0').rstrip('.')


def _points(ring):
    # Only the vertical axis changes between pattern coordinates and SVG.
    return ' '.join(f'{_mm(x)},{_mm(-y)}' for x, y in ring)


def _piece(svg, pc):
    try:
        width = float(pc.get('seam_allowance_mm', 0))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("缝份宽度无效") from exc
    if not math.isfinite(width) or width < 0:
        raise ValueError("缝份宽度须为非负有限数")
    seam = allowance._outline(pc)
    if width:
        cut = allowance.contour(pc, width)
    else:
        if not extend._simple(seam):
            raise ValueError("纸样轮廓自交或重叠")
        cut = seam

    group = ET.SubElement(svg, 'g', {'data-name': pc['name']})
    ET.SubElement(group, 'polygon', {'class': 'cut', 'stroke': '#111111', 'points': _points(cut)})
    if width:
        ET.SubElement(group, 'polygon', {'class': 'seam', 'stroke': '#145690',
                                         'stroke-dasharray': '4 2', 'points': _points(seam)})
    # A registration mark on the sewing line, never a slit in the cut contour.
    if pc.get('notches'):
        outline = S.Outline(pc)
        for notch in pc['notches']:
            t = float(notch['t'])
            if notch['edge'] not in outline.edges or not 0 <= t <= 1:
                raise ValueError("剪口位置无效")
            x, y = outline.at(outline.s_of(notch['edge'], t))
            ET.SubElement(group, 'circle', {'class': 'notch', 'stroke': '#a22327',
                                            'cx': _mm(x), 'cy': _mm(-y), 'r': '0.65'})
    return cut


def write(spec, path, pieces=None):
    """Write enabled pieces or explicitly named pieces. Return the piece count."""
    if isinstance(pieces, str):
        pieces = [pieces]
    names = set(pieces) if pieces is not None else None
    svg = ET.Element('svg', {'xmlns': 'http://www.w3.org/2000/svg', 'fill': 'none',
                             'stroke-width': '0.2', 'stroke-linejoin': 'round'})
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for pc in spec['pieces']:
        selected = pc.get('enabled', True) if names is None else pc['name'] in names
        if not selected:
            continue
        try:
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                cut = _piece(svg, pc)
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError) as exc:
            raise ValueError(f"裁片「{pc.get('name', '')}」无法导出，{exc}") from exc
        lo, hi = np.minimum(lo, cut.min(axis=0)), np.maximum(hi, cut.max(axis=0))
    if len(svg) == 0:
        raise ValueError("没有可导出的裁片")

    # One millimetre of space for strokes and marks. One SVG unit is exactly 1 mm.
    width, height = map(_mm, hi - lo + 2)
    svg.set('width', width + 'mm')
    svg.set('height', height + 'mm')
    svg.set('viewBox', f'{_mm(lo[0] - 1)} {_mm(-hi[1] - 1)} {width} {height}')
    ET.indent(svg)
    data = ET.tostring(svg, encoding='utf-8', xml_declaration=True)
    try:
        ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("裁片名称含有 SVG 不支持的字符") from exc

    target = Path(path)
    temp = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with temp:
            temp.write(data)
        Path(temp.name).replace(target)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return len(svg)
