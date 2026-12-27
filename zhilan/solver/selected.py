# SPDX-License-Identifier: GPL-3.0-or-later
"""Solve a selection, retaining the original garment indices for display, cache and dragging."""
import numpy as np

if __package__:
    from .nedo.engine import _indices
else:
    from nedo.engine import _indices


class SelectedPreview:
    """Unassembled panels are absent from physics. Existing seams end on static anchors."""

    def __init__(self, factory, scene, avatar, cfg):
        names = cfg['nedo_names']
        active = set(cfg['selected_pieces'])
        self.anchors = set(cfg['assembly_anchors'])
        keep = active | self.anchors
        initial = np.asarray(scene['Xinit'], dtype=float)
        size = len(initial)
        offs = np.asarray(scene['offs'])
        if (len(names) != len(set(names)) or not active or not keep.issubset(names)
                or self.anchors & active or initial.shape != (size, 3) or not np.isfinite(initial).all()
                or offs.shape != (len(names),) or offs.dtype.kind not in 'iu'
                or offs[0] != 0 or offs[-1] >= size or (offs[1:] <= offs[:-1]).any()):
            raise ValueError('选中裁片与服装网格不一致，请检查裁片名称和摆放')
        self.start = (initial * .001).astype('f')
        lengths = np.diff(np.r_[offs, size])
        include = np.array([name in keep for name in names])
        subset = np.repeat(include, lengths)
        self.moving = np.flatnonzero(np.repeat([name in active for name in names], lengths))
        lookup = self.lookup = np.full(size, -1, dtype='i')
        lookup[subset] = np.arange(subset.sum(), dtype='i')
        self.local = lookup[self.moving]

        def remap(key, width):
            values = lookup[_indices(scene[key], size, width, key)]
            return values[(values >= 0).all(axis=1)]

        local = dict(Xinit=initial[subset], F=remap('F', 3), E_st=remap('E_st', 2),
                     offs=np.cumsum(lengths[include]) - lengths[include])
        for key, label in (('E_st', 'E_seam'), ('E_st_off', 'E_seam_off')):
            if label in scene:
                mapped = lookup[_indices(scene[key], size, 2, key)]
                included = (mapped >= 0).all(axis=1)
                local[key] = mapped[included]
                local[label] = np.asarray(scene[label])[included]
        if 'flat' in scene:
            local['flat'] = scene['flat'][subset]
        pins = []
        for pin in cfg.get('pins', ()):
            ids = _indices(np.asarray(pin['verts']).reshape(-1, 1), size, 1, '固定点').ravel()
            mask = subset[ids]
            if mask.any():
                weights = np.broadcast_to(np.asarray(pin.get('w', 1.)), ids.shape)
                pins.append(dict(pin, verts=lookup[ids[mask]], w=weights[mask]))
        options = dict(cfg, nedo_names=[n for n in names if n in keep], pins=pins,
                       frozen_pieces=sorted(self.anchors | (set(cfg.get('frozen_pieces', ())) & active)),
                       elastic=[e for e in cfg.get('elastic', ()) if e['piece'] in keep])
        for key in ('nedo_tension', 'nedo_piece_support'):
            if key in cfg:
                options[key] = {n: value for n, value in cfg[key].items() if n in keep}
        if cfg.get('gather_rest_edges'):
            sewn = set(local['E_st'].ravel())
            options['gather_rest_edges'] = [
                (int(lookup[a]), int(lookup[b]), mm) for a, b, mm in cfg['gather_rest_edges']
                if lookup[a] in sewn and lookup[b] in sewn]
        self.solver = factory(local, avatar, options)
        self.diagnostics = self.solver.diagnostics
        self.diagnostics.update(selected=sorted(active), anchors=sorted(self.anchors),
                                parked=sorted(set(names) - keep))

    def params(self, values):
        if 'frozen' in values:
            values = dict(values, frozen=self.anchors.union(values['frozen']))
        self.solver.params(values)

    def grab(self, data):
        if data and not data.get('stroke'):
            ids = _indices(np.asarray(data['verts']).reshape(-1, 1), len(self.start), 1, '拖拽目标').ravel()
            ids = self.lookup[ids]
            ids = ids[ids >= 0]
            data = dict(data, verts=ids) if len(ids) else None
        self.solver.grab(data)

    def step(self):
        frame = self.solver.step()
        if frame is self.solver.start:
            return self.start
        result = self.start.copy()
        result[self.moving] = frame[self.local]
        return result

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.solver.close()
