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

