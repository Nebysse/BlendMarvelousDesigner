# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporary seam topology for close, sewn AC9 panels. Never edit the Blender mesh."""
from dataclasses import dataclass
import numpy as np

@dataclass
class ClothMap:
    x: np.ndarray
    faces: np.ndarray
    forward: np.ndarray
    first: np.ndarray
    pairs: np.ndarray
    joined: int
    def expand(self, xyz):
        return xyz[self.forward]

def _normals(x, f):
    a,b,c=f.T
    return np.cross(x[b]-x[a],x[c]-x[a])


def point_stitches(scene, faces, mapping):
    """Integrate remaining point springs over their two reference seam arcs.

    The (i, j, j) form never interpolates along an edge. Its unused ratio
    stores -weight, leaving ordinary (i, j, k) barycentric stitches intact.
    Half of each incident boundary edge belongs to each sample. A repeated
    gather anchor shares its arc among all its partners.
    """
    s = mapping.pairs
    indices = np.column_stack((s, s[:, 1]))
    ratios = np.zeros(len(s), 'f')
    if not len(s):
        return indices, ratios
    all_pairs = np.asarray(scene['E_st'], dtype='i').reshape(-1, 2)
    degree = np.bincount(all_pairs.ravel(), minlength=len(mapping.forward))
    # Work on original charts: the welded side of a seam is no longer a
    # boundary in the merged mesh. Include it in neighbouring arc lengths.
    hit = degree[faces] > 0
    fi, corner = np.nonzero(hit & np.roll(hit, -1, axis=1))
    edges = np.column_stack((faces[fi, corner], faces[fi, (corner + 1) % 3]))
    edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = edges[count == 1]
    coords = np.asarray(scene['flat'] if 'flat' in scene else scene['Xinit'], dtype=float)
    delta = coords[boundary[:, 0]] - coords[boundary[:, 1]]
    lengths = np.linalg.norm(delta, axis=1)
    arcs = .5 * np.bincount(boundary.ravel(), weights=np.repeat(lengths, 2), minlength=len(degree))
    # Isolated tacks and internal seam samples have no boundary quadrature.
    # A 6 mm sample keeps the original reference spring strength.
    ends = mapping.first[s]
    arc = np.where(arcs[ends] > 0., arcs[ends] / 6., 1.) / degree[ends]
    weights = np.clip(arc.mean(axis=1), .05, 2.)
    if not np.isfinite(weights).all():
        raise ValueError('缝合点参考长度无效。')
    ratios[:] = -weights
    return indices, ratios


def close_seams(x, f, pairs, pinned=None, distance=.012):
    """Coalesce disjoint, close vertex pairs only. Keep the rest as physical springs."""
    x=np.ascontiguousarray(x,'f')
    f=np.ascontiguousarray(f,'i')
    pairs=np.ascontiguousarray(pairs,'i').reshape(-1,2)
    n=len(x)
    if (not n or x.shape!=(n,3) or not np.isfinite(x).all() or not len(f) or
            f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=n or
            (pairs.size and (pairs.min()<0 or pairs.max()>=n))):
        raise ValueError("裁片网格或缝合点数据无效。")
    ids=np.arange(n,dtype='i')
    a,b=pairs.T
    count=np.bincount(pairs.ravel(),minlength=n)
    chosen=(count[a]==1)&(count[b]==1)&(a!=b)&(np.linalg.norm(x[a]-x[b],axis=1)<=distance)
    if pinned is not None:
        chosen&=~(pinned[a]|pinned[b])
    if distance<=0:
        chosen[:]=False
    if chosen.any():
        ref=_normals(x,f)
        area2=np.einsum('ij,ij->i',ref,ref)
        for _ in range(6):
            src,dst=pairs[chosen].T
            trial=x.copy()
            trial[src]=trial[dst]=.5*(x[src]+x[dst])
            normals=_normals(trial,f)
            bad=(np.einsum('ij,ij->i',normals,ref)<.15*area2)|(np.einsum('ij,ij->i',normals,normals)<1.e-23)
            if not bad.any():break
            mask=np.zeros(n,bool)
            mask[f[bad]]=True
            chosen&=~(mask[a]|mask[b])
        else:
            chosen[:]=False
        if chosen.any():
            ids[dst]=src
            x=trial
    first,forward=np.unique(ids,return_inverse=True)
    forward=forward.astype('i',copy=False).ravel()
    residual=forward[pairs[~chosen]]
    residual=residual[residual[:,0]!=residual[:,1]]
    return ClothMap(np.ascontiguousarray(x[first]),np.ascontiguousarray(forward[f]),forward,
                    first.copy(),residual,int(np.count_nonzero(chosen)))

