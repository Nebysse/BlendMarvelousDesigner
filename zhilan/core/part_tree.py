# SPDX-License-Identifier: GPL-3.0-or-later
"""Display collections for garment parts. Piece identity is always the spec name.

Only the tree is edited. It has no effect on seams, BOM garment ownership,
simulation order or Blender object parenting.
"""
import re
from uuid import NAMESPACE_URL, uuid4, uuid5

from . import roles


ROOT = 'root'
_PARTS = {
    'shirt': '衬衫', 'blouse': '衬衫', 'bodice': '上身', 'body': '衣身',
    'front': '前片', 'back': '后片', 'sleeve': '袖片', 'puff': '泡泡袖',
    'cuff': '袖口', 'collar': '领片', 'strap': '吊带', 'belt': '腰封',
    'waistband': '腰头', 'skirt': '裙片', 'base': '内裙', 'ruffle': '荷叶边',
    'bow': '蝴蝶结', 'knot': '结芯', 'pocket': '口袋', 'leg': '裤腿',
}
_SIDES = {'l': '左', 'r': '右', 'f': '前片', 'b': '后片',
          'left': '左', 'right': '右', 'front': '前片', 'back': '后片'}
_UNITS = {'body': '衣身', 'neck': '衣领', 'sleeve': '衣袖',
          'waist': '腰封', 'leg': '裤腿', 'trim': '配件'}
_SECTIONS = (
    ('蝴蝶结', r'蝴蝶结|结芯|\b(?:bow|knot)\b'),
    ('衣袖', r'袖|\b(?:puff|sleeve|cuff)\b'),
    ('衣领', r'领|衿|\b(?:collar|neckband)\b'),
    ('吊带', r'肩带|吊带|\bstrap\b'),
    ('腰封', r'腰|\b(?:waistband|belt)\b'),
    ('裙摆', r'裙|荷叶边|\b(?:base|skirt|ruffle|r\d+)\b'),
    ('裤腿', r'裤|\b(?:leg|pants|trousers)\b'),
    ('口袋', r'口袋|袋盖|\bpocket\b'),
    ('上身', r'上身|\bbodice\b'),
    ('衣身', r'衣身|衬[衫衣]|[前后侧]片|\b(?:shirt|blouse|body|front|back)\b'),
)


def piece_label(pc):
    """Respect authored labels and retain arbitrary identifiers verbatim."""
    if label := (pc.get('label') or '').strip():
        return label
    name = pc['name']
    words = re.split(r'[ ._-]+', name.lower())
    side = _SIDES.get(words[1], '') if len(words) == 2 else ''
    if len(words) > 1 and not side:
        return name
    base = _PARTS.get(words[0])
    if re.fullmatch(r'r\d+', words[0]):
        base = f'第 {words[0][1:]} 层裙摆'
    if not base:
        return name
    return side + base if side in ('左', '右') else base + side


def _section(pc):
    role = roles.role_of(pc)
    if role == 'skirt_panel':
        return '裙摆'
    if role != 'other':
        return _UNITS[roles.unit_of(role)]
    words = re.sub(r'[._-]', ' ', pc['name'] + ' ' + (pc.get('label') or '')).lower()
    return next((name for name, pattern in _SECTIONS if re.search(pattern, words)), '')


def _connections(spec, names):
    """Connected unassigned pieces in source order, ignoring disabled seams."""
    links = {n: [] for n in names}
    for seam in spec.get('seams', []):
        if seam.get('enabled', True):
            a, b = (seam[k]['piece'] for k in ('a', 'b'))
            if a in links and b in links and a != b:
                links[a].append(b)
                links[b].append(a)
    owners = {}
    for name in links:
        if name in owners or not links[name]:
            continue
        stack = [name]
        while stack:
            other = stack.pop()
            if other not in owners:
                owners[other] = name
                stack.extend(links[other])
    return owners


def _automatic(spec, pcs, tree):
    # A declared garment always wins. Infer only a display path for the rest.
    garments = {g['id']: g.get('name') or g['id'] for g in spec.get('garments', [])}
    fabrics = {f['id']: f.get('name') or f['id'] for f in spec.get('fabrics', [])}
    free = {n: pc for n, pc in pcs.items() if not pc.get('garment')}
    sections = {n: _section(pc) for n, pc in pcs.items()}
    kinds = {sections[n] for n in free}
    shirt = any(re.search(r'衬[衣衫]|\b(?:shirt|blouse)\b',
                          (n + ' ' + piece_label(pc)).replace('_', ' '), re.I)
                for n, pc in free.items())
    dress = '吊带' in kinds and '裙摆' in kinds
    connected = _connections(spec, [n for n in free if not sections[n]])
    components = {}
    ids = {}
    used = {}

    def group(parent, key, title):
        path = parent, key
        if path not in ids:
            gid = 'a_' + uuid5(NAMESPACE_URL, repr(path)).hex
            tree[gid] = dict(name=_claim(used, parent, title), parent=parent, pieces=[])
            ids[path] = gid
        return ids[path]

    for n, pc in pcs.items():
        parent = ROOT
        section = sections[n]
        garment = pc.get('garment')
        if garment:
            parent = group(ROOT, ('garment', garment), garments.get(garment, garment))
        elif shirt and section in ('衣身', '衣领', '衣袖'):
            parent = group(ROOT, 'shirt', '衬衫')
        elif dress and section in ('衣身', '上身', '裙摆', '腰封', '吊带'):
            parent = group(ROOT, 'dress', '吊带裙')
        elif not section and n in connected:
            first = connected[n]
            number = components.setdefault(first, len(components) + 1)
            parent = group(ROOT, ('sewn', first), f'缝合组 {number}')
        elif not section and (fabric := pc.get('fabric_id') or pc.get('fabric')):
            parent = group(ROOT, ('fabric', fabric), fabrics.get(fabric, fabric))
        if section and tree[parent]['name'] != section:
            parent = group(parent, section, section)
        tree[parent]['pieces'].append(n)


def _claim(used, parent, name):
    """Reserve a unique display name for generated or recovered collections."""
    siblings = used.setdefault(parent, set())
    title, i = name, 1
    while title in siblings:
        i += 1
        title = f'{name} ({i})'
    siblings.add(title)
    return title


def build(spec, data=None):
    """Build a fresh tree, reconciling a saved hierarchy with the current pieces."""
    pcs = {pc['name']: pc for pc in spec.get('pieces', [])}
    tree = {ROOT: dict(name=spec.get('name') or '服装', parent='', pieces=[])}
    if not isinstance(data, dict) or not isinstance(data.get(ROOT), dict):
        _automatic(spec, pcs, tree)
        return tree

    # Recreate each list, so a redraw or a cancelled operation never edits saved data.
    pending = dict.fromkeys(pcs)
    for gid, item in data.items():
        if not isinstance(gid, str) or not gid or not isinstance(item, dict):
            continue
        name = item.get('name')
        if not isinstance(name, str) or not name.strip():
            name = tree[ROOT]['name'] if gid == ROOT else '集合'
        parent = item.get('parent')
        names = item.get('pieces')
        direct = []
        if isinstance(names, list):
            for n in names:
                if isinstance(n, str) and n in pending:
                    direct.append(n)
                    del pending[n]
        tree[gid] = dict(name=name.strip(), parent=parent if isinstance(parent, str) else ROOT, pieces=direct)
    tree[ROOT]['parent'] = ''
    tree[ROOT]['pieces'].extend(pending)
    # Repair orphans and cut a single link per cycle, including self-parenting.
    resolved = {ROOT}
    for gid in tree:
        seen = set()
        while gid not in resolved:
            seen.add(gid)
            parent = tree[gid]['parent']
            if parent in seen or parent not in tree:
                tree[gid]['parent'] = ROOT
                break
            gid = parent
        resolved.update(seen)
    used = {}
    for item in tree.values():
        item['name'] = _claim(used, item['parent'], item['name'])
    return tree


def _group(tree, gid):
    if not isinstance(gid, str) or gid not in tree:
        raise ValueError('集合已不存在')
    return tree[gid]


def descendants(tree, gid):
    """Group ids in display order, including gid itself."""
    _group(tree, gid)
    children = {}
    for key, group in tree.items():
        children.setdefault(group['parent'], []).append(key)
    stack, result = [gid], []
    while stack:
        node = stack.pop()
        result.append(node)
        stack.extend(reversed(children.get(node, ())))
    return result


def members(tree, gid):
    return [n for key in descendants(tree, gid) for n in tree[key]['pieces']]


def _title(tree, parent, name, exclude=None):
    if not isinstance(name, str) or not name.strip():
        raise ValueError('集合名称不能为空')
    name = name.strip()
    if any(i != exclude and g['parent'] == parent and g['name'] == name for i, g in tree.items()):
        raise ValueError('同一父级中已有同名集合')
    return name


def add_group(tree, parent, name):
    _group(tree, parent)
    gid = 'g_' + uuid4().hex
    tree[gid] = dict(name=_title(tree, parent, name), parent=parent, pieces=[])
    return gid


def rename_group(tree, gid, name):
    item = _group(tree, gid)
    item['name'] = _title(tree, item['parent'], name, gid)


def move_group(tree, gid, parent):
    item = _group(tree, gid)
    _group(tree, parent)
    if gid == ROOT or parent in descendants(tree, gid):
        raise ValueError('不能移动根集合或将集合移入自己及其子集合')
    _title(tree, parent, item['name'], gid)
    item['parent'] = parent


def move_pieces(tree, names, gid):
    dest = _group(tree, gid)
    try:
        requested = {names} if isinstance(names, str) else set(names)
    except TypeError as exc:
        raise ValueError('裁片选择无效') from exc
    if not requested or not requested.issubset(members(tree, ROOT)):
        raise ValueError('请选择当前服装中的裁片')
    for group in tree.values():
        if group is not dest:
            dest['pieces'].extend(n for n in group['pieces'] if n in requested)
            group['pieces'] = [n for n in group['pieces'] if n not in requested]


def remove_group(tree, gid):
    """Dissolve one collection. Its direct pieces and children move up a level."""
    if gid == ROOT:
        raise ValueError('不能解散根集合')
    group = _group(tree, gid)
    parent = group['parent']
    del tree[gid]
    tree[parent]['pieces'].extend(group['pieces'])
    used = {parent: {g['name'] for g in tree.values() if g['parent'] == parent}}
    for child in tree.values():
        if child['parent'] == gid:
            child['name'] = _claim(used, parent, child['name'])
            child['parent'] = parent
