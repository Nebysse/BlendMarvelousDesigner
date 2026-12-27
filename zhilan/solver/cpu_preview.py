# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable, NumPy-only XPBD cloth preview. No OpenCL, DLL, or bpy dependency.

The interface matches the live file worker, not NeDO's internal GPU state.
All positions are in metres; original pattern coordinates are in millimetres.
CPU mode is a separate approximate physical model, not NeDO on the CPU.
"""
from time import perf_counter
import heapq
import math
import numpy as np

EPS = 1.e-12
REL_EPS = 64*np.finfo(np.float64).eps
REFERENCE_MASS = 1.e-5  # 10 mm square of 100 g/m² cloth, in kg

def points(value, width, name):
    p = np.ascontiguousarray(value, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != width or not np.isfinite(p).all():
        raise ValueError(f'{name} coordinates invalid')
    return p

def indices(value, n, width, name):
    a = np.asarray(value)
    if not a.size:
        return np.empty((0,width), dtype=np.int32)
    if a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in 'iu' or a.min()<0 or a.max()>=n:
        raise ValueError(f'{name} indices invalid')
    return np.ascontiguousarray(a, dtype=np.int32)

def dot(a,b):
    return np.einsum('...i,...i->...',a,b)

def closest_pair(p, t):
    """Broadcastable point/triangle closest points with barycentric weights."""
    a,b,c = t[...,0,:],t[...,1,:],t[...,2,:]
    ab,ac=b-a,c-a
    ap=p-a
    aa,bb,cc=dot(ab,ab),dot(ab,ac),dot(ac,ac)
    den=aa*cc-bb*bb
    # The determinant has units m^4. Test conditioning, not absolute area.
    regular=den>REL_EPS*aa*cc
    safe=np.where(regular,den,1.)
    v=(cc*dot(ap,ab)-bb*dot(ap,ac))/safe
    w=(aa*dot(ap,ac)-bb*dot(ap,ab))/safe
    u=1-v-w
    valid=regular&(u>=0)&(v>=0)&(w>=0)
    q=a+v[...,None]*ab+w[...,None]*ac
    bary=np.stack((u,v,w),axis=-1)
    ds=np.where(valid,dot(p-q,p-q),np.inf)
    for i,j,x,y in ((0,1,a,b),(1,2,b,c),(2,0,c,a)):
        d=y-x
        length2=dot(d,d)
        f=np.clip(dot(p-x,d)/np.where(length2>0,length2,1.),0,1)
        z=x+f[...,None]*d
        dist=dot(p-z,p-z)
        better=dist<ds
        q=np.where(better[...,None],z,q)
        weights=np.zeros_like(bary);weights[...,i]=1-f;weights[...,j]=f
        bary=np.where(better[...,None],weights,bary)
        ds=np.minimum(ds,dist)
    return q,bary,ds

def _morton(center):
    """Sort nearby primitives together without recursively sorting Python objects."""
    unit=(center-center.min(axis=0))/np.maximum(np.ptp(center,axis=0),EPS)
    bits=(unit*1023).astype(np.uint32)
    for shift,mask in ((16,0x030000FF),(8,0x0300F00F),(4,0x030C30C3),(2,0x09249249)):
        bits=(bits|(bits<<shift))&mask
    code=bits[:,0]|(bits[:,1]<<1)|(bits[:,2]<<2)
    return np.argsort(code,kind='stable').astype(np.int32)


class BoxTree:
    """Packed AABB levels. Traverse two trees in NumPy batches, including swept boxes."""
    def __init__(self,lo,hi,order=None):
        self.order=_morton(lo+hi) if order is None else order
        lo,hi=lo[self.order],hi[self.order]
        self.levels=[]
        while True:
            self.levels.append((lo.T.copy(),hi.T.copy()))
            if len(lo)==1:break
            # A lone last child gets its own parent.
            lo=np.minimum.reduceat(lo,np.arange(0,len(lo),2),axis=0)
            hi=np.maximum.reduceat(hi,np.arange(0,len(hi),2),axis=0)

    def pairs(self,other,gap):
        """Yield candidate leaf indices. Self traversal visits unordered pairs once."""
        def visit(a,b,i,j):
            left,right=self.levels[i]
            lower,upper=other.levels[j]
            if self is other:
                keep=(a<=b) if i else (a<b)
                a,b=a[keep],b[keep]
            # Drop padded children before indexing the packed levels.
            good=(a<left.shape[1])&(b<lower.shape[1])
            a,b=a[good],b[good]
            for k in range(3):
                keep=(left[k,a]<=upper[k,b]+gap)&(lower[k,b]<=right[k,a]+gap)
                a,b=a[keep],b[keep]
            if not len(a):return
            if i==0 and j==0:
                yield self.order[a],other.order[b]
                return
            for start in range(0,len(a),32768):
                u,v=a[start:start+32768],b[start:start+32768]
                if i and j:
                    aa=np.stack((2*u,2*u,2*u+1,2*u+1)).ravel()
                    bb=np.stack((2*v,2*v+1,2*v,2*v+1)).ravel()
                elif i:
                    aa,bb=np.r_[2*u,2*u+1],np.r_[v,v]
                else:
                    aa,bb=np.r_[u,u],np.r_[2*v,2*v+1]
                yield from visit(aa,bb,max(i-1,0),max(j-1,0))
        root=np.zeros(1,np.int32)
        yield from visit(root,root,len(self.levels)-1,len(other.levels)-1)


class TriangleTree:
    """Static avatar surface. Find the first front-side crossing or nearest endpoint."""
    def __init__(self, v, faces):
        xyz=v[faces]
        u,v=xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]
        normal=np.cross(u,v)
        norm2=dot(normal,normal)
        valid=norm2>REL_EPS*dot(u,u)*dot(v,v)
        self.norm=normal[valid]/np.sqrt(norm2[valid,None])
        self.xyz=xyz[valid]
        self.tree=BoxTree(self.xyz.min(axis=1),self.xyz.max(axis=1)) if valid.any() else None

    def nearest(self, old, p, radius):
        m=len(p)
        best=np.full(m,1.+radius*radius)
        which=np.full(m,-1,dtype=np.int32)
        nearest=np.zeros_like(p)
        if self.tree is None:return which,nearest,best
        boxes=BoxTree(np.minimum(old,p),np.maximum(old,p))
        for ids,faces in boxes.pairs(self.tree,radius):
            tri=self.xyz[faces]
            prior=old[ids]
            end=p[ids]
            q,_,dist2=closest_pair(end,tri)
            score=1.+dist2
            n=self.norm[faces]
            d0=dot(prior-tri[:,0],n)
            d1=dot(end-tri[:,0],n)
            cross=np.flatnonzero((d0>0)&(d1<=0))
            if len(cross):
                time=d0[cross]/(d0[cross]-d1[cross])
                hit=prior[cross]+(end[cross]-prior[cross])*time[:,None]
                _,_,err=closest_pair(hit,tri[cross])
                inside=err<1.e-20
                selected=cross[inside]
                # Preserve lateral motion when sliding off an edge during the step.
                q[selected]=end[selected]-n[selected]*d1[selected,None]
                score[selected]=time[inside]
            valid=np.flatnonzero(score<best[ids])
            if not len(valid):continue
            order=valid[np.lexsort((score[valid],ids[valid]))]
            take=order[np.r_[True,np.diff(ids[order])!=0]]
            rows=ids[take]
            which[rows]=faces[take]
            nearest[rows]=q[take]
            best[rows]=score[take]
        return which,nearest,best


def _contact_basis(x,edges):
    """Relative position r + a*u + b*v of two edge points or a vertex and a face."""
    if edges:
        return x[:,0]-x[:,2],x[:,1]-x[:,0],x[:,2]-x[:,3]
    return x[:,0]-x[:,1],x[:,1]-x[:,2],x[:,1]-x[:,3]


def _crossings(before,after):
    """Find sign-changing roots of the swept four-point signed volume on [0,1].

    Split at the cubic's stationary points first. Two crossings can occur with
    identical initial/final signs. Coplanar motion is left to the proximity pass.
    """
    r,u,v=before
    dr,du,dv=(b-a for a,b in zip(before,after))
    n0=np.cross(u,v)
    n1=np.cross(du,v)+np.cross(u,dv)
    n2=np.cross(du,dv)
    a=dot(dr,n2)
    b=dot(dr,n1)+dot(r,n2)
    c=dot(dr,n0)+dot(r,n1)
    d=dot(r,n0)
    discriminant=b*b-3*a*c
    q=-b-np.copysign(np.sqrt(np.maximum(discriminant,0)),b)
    t1=np.divide(q,3*a,out=np.ones_like(q),where=(discriminant>0)&(a!=0))
    t2=np.divide(c,q,out=np.ones_like(q),where=(discriminant>0)&(q!=0))
    t1[(t1<=0)|(t1>1)]=1.
    t2[(t2<=0)|(t2>1)]=1.
    low=np.zeros_like(a)
    y0=d
    for high in (np.minimum(t1,t2),np.maximum(t1,t2),np.ones_like(a)):
        y1=((a*high+b)*high+c)*high+d
        ids=np.flatnonzero((low<high)&(y0!=0)&(y0*y1<=0))
        if len(ids):
            lo,hi=low[ids],high[ids]
            aa,bb,cc,dd=a[ids],b[ids],c[ids],d[ids]
            sign=y0[ids]
            for _ in range(24):
                mid=.5*(lo+hi)
                left=(((aa*mid+bb)*mid+cc)*mid+dd)*sign>0
                lo=np.where(left,mid,lo)
                hi=np.where(left,hi,mid)
            yield ids,hi
        low,y0=high,y1


def _parameters(basis,edges):
    r,u,v=basis
    n=np.cross(u,v)
    den=dot(n,n)
    valid=den>REL_EPS*dot(u,u)*dot(v,v)
    safe=np.where(valid,den,1.)
    a=-dot(np.cross(r,v),n)/safe
    b=dot(np.cross(r,u),n)/safe
    if edges:
        valid&=(a>0)&(a<1)&(b>0)&(b<1)
        weights=np.column_stack((1-a,a,b-1,-b))
    else:
        valid&=(a>=-1.e-7)&(b>=-1.e-7)&(a+b<=1+1.e-7)
        weights=np.column_stack((np.ones_like(a),a+b-1,-a,-b))
    return valid,weights,n/np.sqrt(safe[:,None])


def _friction(motion,normal,depth,mu):
    tangent=motion-normal*dot(motion,normal)[:,None]
    speed=np.linalg.norm(tangent,axis=1)
    return tangent*np.minimum(1.,mu*depth/np.maximum(speed,EPS))[:,None]

def radial_surface_limit(points_, triangles, center):
    """Outermost ray hit of frozen annular cloth, for explicit cylindrical layer-order tests.
    Positions are metres. A non-hit returns -inf. This is not general cloth CCD.
    """
    p=np.asarray(points_,float);tri=np.asarray(triangles,float);center=np.asarray(center,float)
    radial=p[:,:2]-center
    r=np.linalg.norm(radial,axis=1)
    direction=radial/np.maximum(r[:,None],EPS)
    a,b,c=tri[:,0],tri[:,1],tri[:,2]
    v0,v1=b-a,c-a
    n=np.cross(v0,v1)
    d00,d01,d11=dot(v0,v0),dot(v0,v1),dot(v1,v1)
    determinant=d00*d11-d01*d01
    zlo,zhi=tri[:,:,2].min(axis=1),tri[:,:,2].max(axis=1)
    base=dot(a[:,:2]-center,n[:,:2])+a[:,2]*n[:,2]
    limits=np.full(len(p),-np.inf)
    for start in range(0,len(p),64):
        end=min(start+64,len(p));z=p[start:end,2]
        den=direction[start:end]@n[:,:2].T
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(base[None,:]-z[:,None]*n[None,:,2])/den
        active=(z[:,None]>=zlo[None,:]-1e-9)&(z[:,None]<=zhi[None,:]+1e-9)&(abs(den)>EPS)&(t>EPS)&(determinant[None,:]>EPS**2)
        t_safe=np.where(active,t,0.)
        qxy=center+direction[start:end,None,:]*t_safe[:,:,None]-a[None,:,:2]
        qz=z[:,None]-a[None,:,2]
        d20=np.einsum('ijk,jk->ij',qxy,v0[:,:2])+qz*v0[None,:,2]
        d21=np.einsum('ijk,jk->ij',qxy,v1[:,:2])+qz*v1[None,:,2]
        u=(d11*d20-d01*d21)/np.maximum(determinant,EPS**2)
        v=(d00*d21-d01*d20)/np.maximum(determinant,EPS**2)
        active&=(u>=-1.e-7)&(v>=-1.e-7)&(u+v<=1+1.e-7)
        limits[start:end]=np.where(active,t_safe,-np.inf).max(axis=1)
    return limits


def edge_groups(pairs):
    """Greedy graph coloring: within a group every endpoint is unique."""
    used={}
    buckets=[]
    for k,(a,b) in enumerate(pairs):
        forbidden=used.get(int(a),0)|used.get(int(b),0)
        color=0
        while forbidden & (1<<color):color+=1
        if color==len(buckets):buckets.append([])
        buckets[color].append(k)
        used[int(a)]=used.get(int(a),0)|(1<<color)
        used[int(b)]=used.get(int(b),0)|(1<<color)
    return [np.asarray(b,dtype=np.int32) for b in buckets]

def topology(faces):
    edges={}
    for a,b,c in faces:
        for i,j,k in ((a,b,c),(b,c,a),(c,a,b)):
            edges.setdefault(tuple(sorted((int(i),int(j)))),[]).append(int(k))
    e=np.array(list(edges),np.int32).reshape(-1,2)
    hinges=np.array([(*edge,*sorted(v)) for edge,v in edges.items()
                     if len(v)==2 and v[0]!=v[1]],np.int32).reshape(-1,4)
    return e,hinges


class SignedHinges:
    """One XPBD angular pass per substep to complement opposite-vertex springs."""
    @staticmethod
    def geometry(x,hinges):
        a,b,c,d=x[hinges.T]
        edge=b-a
        length=np.linalg.norm(edge,axis=1)
        axis=edge/np.maximum(length,EPS)[:,None]
        p,q=c-a,d-a
        u,v=dot(p,axis),dot(q,axis)
        p-=u[:,None]*axis
        q-=v[:,None]*axis
        hp,hq=dot(p,p),dot(q,q)
        cp=np.cross(axis,p)
        angle=np.arctan2(-dot(cp,q),-dot(p,q))
        gc=-cp/np.maximum(hp,EPS**2)[:,None]
        gd=np.cross(axis,q)/np.maximum(hq,EPS**2)[:,None]
        gb=-(u[:,None]*gc+v[:,None]*gd)/np.maximum(length,EPS)[:,None]
        return angle,(-gc-gd-gb,gb,gc,gd),np.minimum(np.minimum(hp,hq),length**2)

    def __init__(self,hinges,ref,compliance):
        self.keys=hinges
        paper=ref.shape[1]==2
        positions=np.column_stack((ref,np.zeros(len(ref)))) if paper else ref
        angle,_,height2=self.geometry(positions,hinges)
        self.target=np.zeros_like(angle) if paper else angle
        # The linearized spring acts through a quarter-height lever arm.
        self.compliance=16.*compliance/np.maximum(height2,EPS**2)

    def project(self,x,w,dt,active):
        if not len(self.keys):return
        angle,grad,height2=self.geometry(x,self.keys)
        delta=angle-self.target
        delta=np.arctan2(np.sin(delta),np.cos(delta))
        denom=self.compliance/(dt*dt)
        for ids,g in zip(self.keys.T,grad):
            denom+=w[ids]*dot(g,g)
        step=np.where(active[self.keys[:,0]]&(height2>EPS**2),-delta/denom,0.)
        for ids,g in zip(self.keys.T,grad):
            np.add.at(x,ids,g*(w[ids]*step)[:,None])

class Constraints:
    def __init__(self, pairs, rest, compliance):
        self.pairs=pairs
        self.rest=np.asarray(rest,float)
        self.compliance=np.broadcast_to(np.asarray(compliance,float),self.rest.shape).copy()
        self.colors=edge_groups(pairs)
        self.lam=np.zeros(len(pairs))
    def prepare(self,w,dt,active):
        self.groups=[]
        alpha=self.compliance/(dt*dt)
        enabled=active[self.pairs].all(axis=1)&(w[self.pairs]>0).any(axis=1)
        for group in self.colors:
            ids=group[enabled[group]]
            if not len(ids):continue
            a,b=self.pairs[ids].T
            scale=alpha[ids]
            inv=1./np.maximum(w[a]+w[b]+scale,EPS)
            self.groups.append((ids,a,b,w[a,None],w[b,None],scale,inv))

    def project(self,x):
        for ids,a,b,wa,wb,alpha,inv in self.groups:
            d=x[a]-x[b];ln=np.linalg.norm(d,axis=1)
            dl=-(ln-self.rest[ids]+alpha*self.lam[ids])*inv
            dl[ln<=EPS]=0.
            self.lam[ids]+=dl
            off=d*(dl/np.maximum(ln,EPS))[:,None]
            x[a]+=off*wa
            x[b]-=off*wb


class SeamGroups:
    """Solve all active zero-length seams sharing a vertex simultaneously."""
    def __init__(self,pairs,edges):
        self.pairs=pairs
        self.edges=edges
        self.selection=None
        self.ids=np.empty(0,np.int32)

    def prepare(self,w,active):
        if not len(self.pairs):return
        selected=active[self.pairs].all(axis=1)
        if self.selection is None or not np.array_equal(self.selection,selected):
            self.selection=selected
            links=self.pairs[selected]
            self.ids,inverse=np.unique(links,return_inverse=True)
            parent=np.arange(len(self.ids))
            def root(i):
                while parent[i]!=i:
                    parent[i]=parent[parent[i]]
                    i=parent[i]
                return i
            for a,b in inverse.reshape(-1,2):
                parent[root(a)]=root(b)
            self.groups=np.unique([root(i) for i in range(len(parent))],return_inverse=True)[1]
            # Map the sewn boundary to the same reduced degrees of freedom.
            # Otherwise an edge spanning two heavy panels can be stretched
            # anew by the final zero-gap projection on every iteration.
            group=np.full(len(w),-1,np.int32)
            group[self.ids]=self.groups
            self.membership=group
            mapped=group[self.edges.pairs]
            self.boundary=np.flatnonzero((mapped>=0).all(axis=1)&(mapped[:,0]!=mapped[:,1]))
            self.a,self.b=mapped[self.boundary].T
        if not len(self.ids):return
        inverse=w[self.ids]
        held=inverse==0
        anchored=np.bincount(self.groups,weights=held)>0
        self.anchored=anchored
        mass=np.where(anchored[self.groups],held,1./np.maximum(inverse,EPS))
        total=np.bincount(self.groups,weights=mass)
        self.weights=mass/total[self.groups]
        self.inverse=np.where(anchored,0.,1./total)
        self.free=self.ids[~held]
        self.dst=self.groups[~held]

    def project(self,x):
        if not len(self.ids):return
        positions=x[self.ids]*self.weights[:,None]
        target=np.column_stack([np.bincount(self.groups,weights=axis) for axis in positions.T])
        delta=target[self.a]-target[self.b]
        length=np.linalg.norm(delta,axis=1)
        excess=length-1.15*self.edges.rest[self.boundary]
        taut=excess>0
        if taut.any():
            a,b=self.a[taut],self.b[taut]
            wa,wb=self.inverse[a],self.inverse[b]
            shift=delta[taut]*(excess[taut]/(length[taut]*np.maximum(wa+wb,EPS)))[:,None]
            count=np.bincount(np.r_[a,b],minlength=len(target))
            np.add.at(target,a,-shift*(wa/count[a])[:,None])
            np.add.at(target,b,shift*(wb/count[b])[:,None])
        x[self.free]=target[self.dst]

    def join_contacts(self,x,ids,normals):
        """Keep independently swept seam endpoints on their common outer side."""
        if not len(self.ids) or not len(ids):return
        group=self.membership[ids]
        use=(group>=0)&~self.anchored[group]
        if not use.any():return
        group=group[use]
        n=normals[use]
        q=x[ids[use]]
        points=x[self.ids]*self.weights[:,None]
        target=np.column_stack([np.bincount(self.groups,weights=axis) for axis in points.T])
        # Equal positions may have different pre-contact trajectories and
        # friction offsets. Resolve the deepest outstanding plane per group.
        for _ in range(3):
            depth=dot(q-target[group],n)
            if not (depth>EPS).any():break
            order=np.lexsort((-depth,group))
            first=order[np.r_[True,np.diff(group[order])!=0]]
            take=first[depth[first]>EPS]
            target[group[take]]+=n[take]*depth[take,None]
        x[self.free]=target[self.dst]

class CPUPreview:
    """Original-index live sewing, gravity, pins, drag and ordered layers."""
    def __init__(self, scene, avatar, cfg):
        if cfg.get('nedo_mode') not in ('QUICK','BALANCED') or not cfg.get('live'):
            raise ValueError('CPU mode requires Live Quick or Balanced.')
        if cfg.get('nedo_tack'):
            raise ValueError('CPU 模式暂不支持接触后固定弹性边，请关闭该选项。')
        if cfg.get('nedo_pattern_bands'):
            raise ValueError('CPU 模式暂不支持自动闭环回缩，请使用显式弹性比例。')
        self.cfg=cfg
        if __package__:
            from .nedo.live_seams import LiveSeams
            from .nedo.elastic import support_scales, tension_scales
        else:
            from nedo.live_seams import LiveSeams
            from nedo.elastic import support_scales, tension_scales
        self._live_seams=LiveSeams(scene,avatar,cfg)
        self.start=(points(scene['Xinit'],3,'Garment')*.001).astype(np.float32)
        self.x=self.start.astype(np.float64);self.v=np.zeros_like(self.x)
        n=len(self.x)
        if not n:raise ValueError('Empty garment')
        self.faces=indices(scene['F'],n,3,'Faces')
        self.seams=indices(scene['E_st'],n,2,'Stitches')
        if not len(self.faces) or np.any(self.seams[:,0]==self.seams[:,1]):raise ValueError('Invalid garment topology')
        self.names=list(cfg['nedo_names'])
        off=np.asarray(scene['offs'])
        if (len(self.names)!=len(set(self.names)) or off.dtype.kind not in 'iu' or off.shape!=(len(self.names),) or
            not len(off) or off[0]!=0 or np.any(np.diff(off)<=0) or off[-1]>=n):raise ValueError('Invalid piece offsets')
        self.part=np.repeat(np.arange(len(off)),np.diff(np.r_[off,n]))
        if np.any(self.part[self.faces]!=self.part[self.faces[:,0],None]):raise ValueError('Triangle crosses paper pieces')
        self.uv=points(scene['flat'],2,'Pattern')*.001 if 'flat' in scene else None
        if self.uv is not None and len(self.uv)!=n:raise ValueError('Invalid pattern size')
        if cfg.get('nedo_paper_rest') and self.uv is None:raise ValueError('Paper rest needs flat coordinates')
        ref=self.uv if cfg.get('nedo_paper_rest') else self.x
        edges,hinges=topology(self.faces)
        bend=hinges[:,2:]
        rest=lambda z: np.linalg.norm(ref[z[:,0]]-ref[z[:,1]],axis=1)
        defs=cfg.get('fabric_pieces') or {}
        density=np.array([float(defs.get(name,{}).get('rho',cfg.get('density',.1))) for name in self.names])
        bendk=np.array([float(defs.get(name,{}).get('D',(cfg.get('mi') or {}).get('D',2e-6))) for name in self.names])
        if not np.isfinite(density).all() or not np.isfinite(bendk).all() or np.any(density<=0) or np.any(bendk<0):
            raise ValueError('Invalid fabric parameters')
        # Keep the compliance calibration independent of which panels are loaded.
        t=ref[self.faces];u,v=t[:,1]-t[:,0],t[:,2]-t[:,0]
        area=.5*np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]) if ref.shape[1]==2 else .5*np.linalg.norm(np.cross(u,v),axis=1)
        if np.any(area<=EPS):raise ValueError('Degenerate cloth triangles')
        mass=np.zeros(n)
        np.add.at(mass,self.faces.ravel(),np.repeat(area*density[self.part[self.faces[:,0]]]/3,3))
        if np.any(mass<=EPS):raise ValueError('Garment has isolated vertices')
        self.mass_inv=REFERENCE_MASS/mass
        paper_rest = rest(edges)
        # Optional explicit eased sewing-edge rest lengths from the common pattern mesher.
        # This represents gathers below the mesh resolution, NOT a shrink of the entire flounce.
        # The original paper/redraft coordinates and all non-gathered edges remain unchanged.
        gather = cfg.get('gather_rest_edges') or []
        if gather:
            if not cfg.get('nedo_paper_rest'):
                raise ValueError('Gathered seam rest requires paper pattern rest')
            lookup = {tuple(sorted(map(int, edge))): i for i, edge in enumerate(edges)}
            sewn = set(map(int, self.seams.ravel()))
            used = set()
            for record in gather:
                if not isinstance(record, (tuple,list)) or len(record)!=3:
                    raise ValueError('Invalid gather rest record')
                a,b,mm=record
                if type(a) is not int or type(b) is not int or type(mm) not in (int,float):
                    raise ValueError('Invalid gather rest edge values')
                key=tuple(sorted((a,b)))
                i=lookup.get(key)
                if i is None or i in used or a not in sewn or b not in sewn:
                    raise ValueError('Gather rest must map a unique sewn cloth edge')
                length=float(mm)*.001
                if not math.isfinite(length) or not .2*paper_rest[i]<=length<=paper_rest[i]+1.e-9:
                    raise ValueError('Gather rest must be 20–100% of the original edge')
                used.add(i)
                paper_rest[i]=length
        tension=tension_scales(self.names,cfg.get('nedo_tension',{}))
        stretch=1.e-8 if tension is None else 1.e-8/tension[self.part[edges[:,0]]]
        self.edges=Constraints(edges,paper_rest,stretch)
        self.base_lengths=self.edges.rest.copy()
        scale=np.clip(bendk[self.part[bend[:,0]]]/2.e-6,.16,9.) if len(bend) else np.empty(0)
        self.bend=Constraints(bend,rest(bend),.00018/scale)
        self.hinges=SignedHinges(hinges,ref,self.bend.compliance)
        self.base_bend_lengths=self.bend.rest.copy()
        self.sew=SeamGroups(self.seams,self.edges)
        self.constraints=(self.edges,self.bend)
        self.elastic_edges=[dict(e) for e in cfg.get('elastic',[]) if e.get('line')]
        self.elastic_whole={e['piece']:dict(e) for e in cfg.get('elastic',[]) if not e.get('line')}
        self.whole_defaults={name:dict(e) for name,e in self.elastic_whole.items()}
        self.elastic_target=self.base_lengths.copy()
        self._tethers=None
        self._elastic()
        body=points(avatar['body_co'],3,'Avatar')
        tri=indices(avatar['body_tri'],len(body),3,'Avatar triangles')
        self.body=TriangleTree(body,tri) if len(tri) else None
        self.body_planes=None
        self.gap=float(cfg.get('body_gap',.002))
        if not math.isfinite(self.gap) or not .0001<=self.gap<=.05:raise ValueError('Invalid body gap')
        self.recovery=float(cfg.get('body_recovery_mm',0.))*.001
        if not math.isfinite(self.recovery) or not 0<=self.recovery<=.03:
            raise ValueError('Body recovery radius must be 0–30 mm')
        self.self_gap=.0004
        self.fps=float(cfg.get('fps',60.))
        if not 1<=self.fps<=1000:raise ValueError('Invalid fps')
        self.substeps=max(1,math.ceil((120 if cfg['nedo_mode']=='QUICK' else 180)/self.fps))
        self.iterations=7 if cfg['nedo_mode']=='QUICK' else 10
        self.dt=1/(self.fps*self.substeps)
        self.gravity=abs(float(cfg.get('gravity_z',-9.81))) or 9.81
        self.gravity_on=bool(cfg.get('gravity_z',-9.81))
        self.damping=3.5 if cfg.get('nedo_stabilize',True) else 1.2
        self.support=float(cfg.get('nedo_support',0.))
        if not 0<=self.support<=1 or not math.isfinite(self.gravity):raise ValueError('Invalid support/gravity')
        local=support_scales(self.names,cfg.get('nedo_piece_support',{}),self.support)
        support=np.full(n,self.support) if local is None else local[self.part]
        self.support_weight=np.minimum(.3,120*support*self.dt**2)[:,None]
        self.supported=np.flatnonzero(support)
        self.hard=np.zeros(n,bool)
        for pin in cfg.get('pins',[]):
            ids=indices(np.asarray(pin['verts']).reshape(-1,1),n,1,'Pins').ravel()
            w=np.broadcast_to(np.asarray(pin.get('w',1.)),ids.shape)
            if np.any(w<.999) or pin.get('rest') or pin.get('sink_mm',0):raise ValueError('CPU mode requires hard pins')
            self.hard[ids]=True
        self.frozen=set(cfg.get('frozen_pieces',[]))
        self.locked=set()
        self.targets=self.x.copy()
        self.grabbing=None
        self.grab_origin=None
        self.level=np.array([int((cfg.get('layers') or {}).get(name,0)) for name in self.names])
        self.vlevel=self.level[self.part]
        self.schedule=tuple(sorted(set(self.level))) if cfg.get('nedo_sequential') and len(set(self.level))>1 else ()
        self.delay=int(cfg.get('nedo_layer_delay',1))
        if self.schedule and (self.schedule[0]<0 or self.schedule[-1]>255 or not 1<=self.delay<=36000):
            raise ValueError('Invalid layer schedule')
        self.active=np.zeros(n,bool) if self.schedule else np.ones(n,bool)
        self.radial_center=None;self.radial_stage=-1;self.radial_triangles=None
        if cfg.get('ordered_radial_center_mm') is not None:
            center=np.asarray(cfg['ordered_radial_center_mm'],float)
            if center.shape!=(2,) or not np.isfinite(center).all() or not self.schedule or not cfg.get('nedo_freeze_done'):
                raise ValueError('Ordered radial layers require finite XY centre and sequential frozen layers')
            self.radial_center=center*.001
        self.transitions=[];self.layer_index=-1;self.steps=0;self.advance=False
        self.entered=0; self.entered_at=perf_counter();self.calm=0;self.reference=None
        # One-ring topological exclusions, including seam neighbors; never repel sewn edges.
        e=np.concatenate((edges,self.seams,np.column_stack((np.arange(n),np.arange(n)))),axis=0).astype(np.int64)
        self.excluded=np.unique(np.r_[e[:,0]*n+e[:,1],e[:,1]*n+e[:,0]])
        self.diagnostics=dict(backend='CPU',gpu_only=False,gpu='',solver='XPBD NumPy',tier=cfg['nedo_mode'],
            fps=self.fps,substeps=self.substeps,iterations=self.iterations,verts=n,particles=n,faces=len(self.faces),
            body_faces=len(tri),merged_stitches=0,spring_stitches=len(self.seams),self_collision=True,
            gathered_seam_edges=len(gather),ordered_radial_layers=self.radial_center is not None,layers=self.transitions,rest='paper pattern' if cfg.get('nedo_paper_rest') else 'current 3D garment')
        if self.schedule:self.prepare_step()
    def _elastic(self):
        if __package__:
            from .nedo.elastic import band_faces
        else:  # run_stages.py executes in the standalone solver directory.
            from nedo.elastic import band_faces
        entries=[*self.elastic_whole.values(),*self.elastic_edges]
        if entries and self.uv is None:raise ValueError('Elasticity needs original paper coordinates')
        def target(pair,base):
            out=base.copy()
            if not entries or not len(pair):return out
            d=self.uv[pair[:,1]]-self.uv[pair[:,0]]
            centers=self.uv[pair].mean(axis=1)
            for e in entries:
                if e['piece'] not in self.names:raise ValueError('Unknown elastic piece')
                ids=np.flatnonzero(self.part[pair[:,0]]==self.names.index(e['piece']))
                ratio=float(e['ratio'])
                if not .01<=ratio<=2:raise ValueError('Invalid elastic ratio')
                if e.get('line'):
                    take,direction=band_faces(centers[ids]*1000.,e['line'],float(e.get('w',10.)),
                                              triangles=self.uv[pair[ids]]*1000.)
                    ids=ids[take]
                elif e.get('dir') is not None:
                    direction=np.broadcast_to(np.asarray(e['dir'],float),(len(ids),2))
                else:
                    out[ids]*=ratio;continue
                direction=direction/np.maximum(np.linalg.norm(direction,axis=1)[:,None],EPS)
                parallel=dot(d[ids],direction)
                factor=np.sqrt(np.maximum(0,dot(d[ids],d[ids])+(ratio*ratio-1)*parallel**2))/np.maximum(np.linalg.norm(d[ids],axis=1),EPS)
                out[ids]*=factor
            return out
        self.elastic_target=target(self.edges.pairs,self.base_lengths)
        self.elastic_bend_target=target(self.bend.pairs,self.base_bend_lengths)
        self._tethers=None

    def _prepare_tethers(self,held):
        """Bound extension by the closest anchored path through cloth and seams."""
        fixed=held&self.active
        if (self._tethers is not None and np.array_equal(fixed,self._tethers[0])
                and np.array_equal(self.active,self._tethers[1])):
            return
        self._tethers=(fixed,self.active.copy(),None)
        if not fixed.any() or not (self.active&~held).any():return
        graph=[[] for _ in range(len(self.x))]
        links=np.vstack((self.edges.pairs,self.seams))
        costs=np.r_[self.elastic_target,np.zeros(len(self.seams))]
        active=self.active[links].all(axis=1)
        for (i,j),length in zip(links[active].tolist(),costs[active].tolist()):
            graph[i].append((j,length))
            graph[j].append((i,length))
        distance=np.where(fixed,0.,np.inf)
        root=np.arange(len(self.x))
        queue=[(0.,i) for i in np.flatnonzero(fixed).tolist()]
        while queue:
            d,i=heapq.heappop(queue)
            if d>distance[i]:continue
            for j,length in graph[i]:
                total=d+length
                if total<distance[j]:
                    distance[j]=total
                    root[j]=root[i]
                    heapq.heappush(queue,(total,j))
        ids=np.flatnonzero(~held&np.isfinite(distance))
        # Adding a frozen panel to a partly assembled garment must not snap
        # existing pre-strain to an unassembled chart's shorter path.
        span=np.linalg.norm(self.x[ids]-self.targets[root[ids]],axis=1)
        limit=np.maximum(1.10*distance[ids],span)
        self._tethers=(fixed,self.active.copy(),(ids,root[ids],limit))

    def _limit_extension(self):
        tether=self._tethers[2]
        if tether is None:return
        ids,anchor,limit=tether
        delta=self.x[ids]-self.targets[anchor]
        length=np.linalg.norm(delta,axis=1)
        taut=length>limit
        self.x[ids[taut]]-=delta[taut]*(1.-limit[taut]/length[taut])[:,None]
    def params(self, live):
        if self._live_seams.update(self,live):return
        if 'gravity' in live:self.gravity_on=bool(live['gravity'])
        if 'nedo_stabilize' in live:self.damping=3.5 if live['nedo_stabilize'] else 1.2
        if 'frozen' in live:
            new=set(live['frozen']);added=new-self.frozen
            held=np.isin(self.part,[i for i,n in enumerate(self.names) if n in added])
            self.targets[held]=self.x[held];self.frozen=new
        if live.get('elastic') is not None:
            self.elastic_whole={name:dict(self.whole_defaults.get(name,{}),piece=name,ratio=float(r))
                               for name,r in live['elastic'].items() if name in self.names and float(r)!=1.}
            self._elastic()
    def grab(self, data):
        if not data:
            if self.grabbing is not None:
                # A placement tool, not a slingshot. Remove cursor velocity once.
                self.v[self.grabbing[0]]=0.
            self.grabbing=None
            self.grab_origin=None
            return
        if data.get('stroke'):
            center,direction=points([data['center'],data['view']],3,'Brush')
            radius=float(np.clip(data['radius'],.001,.5))
            dist=np.linalg.norm(self.x-center,axis=1)
            ids=np.flatnonzero((dist<radius)&self.active)
            target=self.x[ids]+direction*(np.maximum(0,1-dist[ids]**2/radius**2)**2*min(.01,.15*radius)*float(np.clip(data['strength'],-1,1)))[:,None]
            self.grabbing=(ids,target,160.);self.grab_origin=None;return
        ids=np.unique(indices(np.asarray(data['verts']).reshape(-1,1),len(self.x),1,'Grab').ravel())
        ids=ids[self.active[ids]]
        if not len(ids):self.grab(None);return
        target=points([data['target']],3,'Grab target')[0]
        if self.grab_origin is None or self.grab_origin[0]!=data.get('id'):
            origin=points([data.get('origin',self.x[ids].mean(axis=0))],3,'Grab origin')[0]
            self.grab_origin=(data.get('id'),self.x-origin)
        strength=float(np.clip(data.get('strength',1.),.1,5.))
        if not math.isfinite(strength):raise ValueError('Invalid grab strength')
        offsets=self.grab_origin[1][ids]
        rate=125.*strength
        if 'radius' in data:
            radius=float(np.clip(data['radius'],.005,.15))
            if not math.isfinite(radius):raise ValueError('Invalid grab radius')
            dist2=dot(offsets,offsets)
            weights=np.maximum(.05,(1-np.minimum(dist2/(radius*radius),1.))**2)
            weights[dist2.argmin()]=1.
            rate=rate*weights[:,None]
        self.grabbing=(ids,target+offsets,rate)

    def _pull(self,old,movable):
        ids,target,rate=self.grabbing
        free=movable[ids]
        delta=(target-old[ids])*(-np.expm1(-rate*self.dt))
        # Limit motion from the actual position, even if the cursor has stopped.
        limit=.9*self.dt
        delta*=limit/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),limit)
        self.x[ids[free]]=old[ids[free]]+delta[free]
    def prepare_step(self):
        if not self.schedule or not (self.layer_index<0 or self.advance):return
        if self.layer_index>=0 and self.cfg.get('nedo_freeze_done'):
            self.locked.update(name for i,name in enumerate(self.names) if self.level[i]<=self.schedule[self.layer_index])
            self.targets[self.active]=self.x[self.active]
            self.v[self.active]=0
        self.layer_index+=1;self.advance=False
        level=self.schedule[self.layer_index]
        self.active=self.vlevel<=level
        self.entered=self.steps;self.entered_at=perf_counter();self.reference=None;self.calm=0
        self.transitions.append(dict(level=int(level),first_step=self.steps+1,pieces=int(np.sum(self.level<=level)),
             vertices=int(self.active.sum()),faces=int(self.active[self.faces].all(axis=1).sum()),
             seams=int(self.active[self.seams].all(axis=1).sum())))
    def _body_contact(self, old, movable):
        ids=np.flatnonzero(movable)
        if self.body is None or not len(ids):return
        radius=max(self.gap*4,.006,self.recovery)
        face,q,score=self.body.nearest(old[ids],self.x[ids],radius)
        use=face>=0
        ids=ids[use]
        normal=self.body.norm[face[use]]
        signed=dot(self.x[ids]-q[use],normal)
        hit=(signed<self.gap)&((signed<0)|(score[use]<1.+self.gap*self.gap))
        ids=ids[hit]
        normal=normal[hit]
        depth=self.gap-signed[hit]
        drag=_friction(self.x[ids]-old[ids],normal,depth,.8)
        self.x[ids]+=normal*depth[:,None]-drag
        self.sew.join_contacts(self.x,ids,normal)
        return ids,normal

    def _contact_batch(self,keys,edges,old,w,accum,count):
        # keys are (vertex, face vertices...) or (edge A, edge B).
        x0=old[keys]
        x1=self.x[keys]
        before=_contact_basis(x0,edges)
        after=_contact_basis(x1,edges)
        inside,coeff,normal=_parameters(after,edges)
        near=inside&(np.abs(dot(after[0],normal))<self.self_gap)
        if not edges:
            # Vertex close to a boundary segment, but outside the face interior.
            outside=np.flatnonzero(~inside)
            if len(outside):
                q,bary,d2=closest_pair(x1[outside,0],x1[outside,1:])
                good=(d2<self.self_gap**2)&(d2>EPS*EPS)
                boundary=outside[good]
                near[boundary]=True
                coeff[boundary,1:]=-bary[good]
                normal[boundary]=(x1[boundary,0]-q[good])/np.sqrt(d2[good,None])
        # A closest endpoint test alone can miss the entire intermediate impact.
        crossed=np.zeros(len(keys),bool)
        for ids,time in _crossings(before,after):
            basis=tuple(a[ids]+(b[ids]-a[ids])*time[:,None] for a,b in zip(before,after))
            valid,weights,direction=_parameters(basis,edges)
            valid&=~crossed[ids]
            rows=ids[valid]
            crossed[rows]=True
            coeff[rows]=weights[valid]
            normal[rows]=direction[valid]
        take=near|crossed
        if not take.any():return
        keys=keys[take]
        coeff=coeff[take]
        normal=normal[take]
        r0=np.einsum('ij,ijk->ik',coeff,x0[take])
        r1=np.einsum('ij,ijk->ik',coeff,x1[take])
        prior=dot(r0,normal)
        normal[np.where(np.abs(prior)>EPS,prior,dot(r1,normal))<0]*=-1.
        depth=np.maximum(0.,self.self_gap-dot(r1,normal))
        # In-plane sewing of perfectly coplanar charts has no preferred side.
        depth[(np.abs(prior)<EPS)&(np.abs(dot(r1,normal))<EPS)]=0.
        masses=w[keys]
        # Near a fully pinned edge only a tiny barycentric coefficient may
        # remain movable. Regularise its inverse leverage rather than launching
        # that vertex to satisfy an effectively unsatisfiable contact.
        weighted=masses*coeff
        denom=np.maximum(dot(weighted,coeff),.5*np.max(np.abs(weighted),axis=1))
        correction=normal*depth[:,None]-_friction(r1-r0,normal,depth,.5)
        scales=weighted/np.maximum(denom[:,None],EPS)
        for k in range(4):
            live=(np.abs(scales[:,k])>EPS)&(depth>0)
            ids=keys[live,k]
            # A contact arbitrarily close to a neighbouring corner must not
            # dilute a full-strength contact at this vertex.
            weight=np.abs(coeff[live,k])
            np.add.at(accum,ids,correction[live]*(weight*scales[live,k])[:,None])
            np.add.at(count,ids,weight)

    def _self_contact(self,old,w):
        if not np.any(w>0):return
        f=self.faces
        e=self.edges.pairs
        ids=np.arange(len(self.x),dtype=np.int32)
        if not self.active.all():
            ids=ids[self.active]
            f=f[self.active[f[:,0]]]
            e=e[self.active[e[:,0]]]
        if not len(f):return
        lo=np.minimum(old,self.x)
        hi=np.maximum(old,self.x)
        vertices=BoxTree(lo[ids],hi[ids])
        faces=BoxTree(lo[f].min(axis=1),hi[f].max(axis=1))
        accum=np.zeros_like(self.x)
        count=np.zeros(len(self.x))
        # Keep frozen vertices in the broad phase. A moving face may hit a frozen tip.
        for is_edge in (False,True):
            if is_edge:
                # Use updated trajectories. An internal diagonal must not dilute
                # an already-solved vertex/face contact on a flat panel.
                lo=np.minimum(old,self.x)
                hi=np.maximum(old,self.x)
                tree=other=BoxTree(lo[e].min(axis=1),hi[e].max(axis=1))
                accum.fill(0)
                count.fill(0)
            else:
                tree,other=vertices,faces
            for a,b in tree.pairs(other,self.self_gap):
                left,right=(e[a],e[b]) if is_edge else (ids[a,None],f[b])
                pair=left[:,:,None].astype(np.int64)*len(self.x)+right[:,None,:]
                idx=np.searchsorted(self.excluded,pair)
                allowed=~(self.excluded[np.minimum(idx,len(self.excluded)-1)]==pair).any(axis=(1,2))
                keys=np.concatenate((left[allowed],right[allowed]),axis=1)
                keys=keys[(w[keys]>0).any(axis=1)]
                if len(keys):
                    self._contact_batch(keys,is_edge,old,w,accum,count)
            self.x+=accum/np.maximum(count[:,None],EPS)
    def _ordered_radial_contact(self,movable):
        # An intentionally marked skirt has a known cylindrical outer/inner order.
        # Previous frill is frozen, and the active upper frill must remain outside it
        # in their common height interval. Never move the inner layer or a hard pin.
        if self.radial_center is None or self.layer_index<2:
            return np.empty(0,np.int32)
        if self.radial_stage!=self.layer_index:
            prev=self.schedule[self.layer_index-1]
            self.radial_triangles=self.x[self.faces[self.vlevel[self.faces[:,0]]==prev]].copy()
            self.radial_stage=self.layer_index
        ids=np.flatnonzero(movable)
        if not len(ids) or not len(self.radial_triangles):
            return np.empty(0,np.int32)
        p=self.x[ids];rxy=p[:,:2]-self.radial_center
        radius=np.linalg.norm(rxy,axis=1)
        limit=radial_surface_limit(p,self.radial_triangles,self.radial_center)
        delta=limit+self.self_gap-radius
        hit=np.isfinite(delta)&(delta>0)&(radius>EPS)
        ids=ids[hit]
        # Bounded per substep to avoid explosive impulses on previously crossed layers.
        self.x[ids,:2]+=rxy[hit]/radius[hit,None]*np.minimum(delta[hit],.012)[:,None]
        return ids

    def step(self,**kwargs):
        self.prepare_step()
        held=self.hard|np.isin(self.part,[i for i,n in enumerate(self.names) if n in self.frozen|self.locked])
        movable=self.active&~held
        w=np.where(movable,self.mass_inv,0.)
        self._prepare_tethers(held)
        self.sew.prepare(w,self.active)
        dt=self.dt
        for c in self.constraints:c.prepare(w,dt,self.active)
        # Ramp rest-length changes; never mutate source chart or vertex order.
        self.edges.rest+=(self.elastic_target-self.edges.rest)*.2
        self.bend.rest+=(self.elastic_bend_target-self.bend.rest)*.2
        for _ in range(self.substeps):
            old=self.x.copy()
            self.v[movable]*=math.exp(-self.damping*dt)
            if self.gravity_on:self.v[movable,2]-=self.gravity*dt
            self.x[movable]+=self.v[movable]*dt
            if len(self.supported):
                ids=self.supported[movable[self.supported]]
                self.x[ids]+=(self.start[ids]-self.x[ids])*self.support_weight[ids]
            if self.grabbing:self._pull(old,movable)
            self.hinges.project(self.x,w,dt,self.active)
            for c in self.constraints:c.lam.fill(0)
            for iteration in range(self.iterations):
                # Feed the last substep's supporting planes back to stretch and
                # sewing. Discard the cache after one substep and run a fresh
                # swept query for the final positions, even on a contact hit.
                if self.body_planes is not None and iteration:
                    ids,normal,origin=self.body_planes
                    delta=self.x[ids]-origin
                    push=np.maximum(-dot(delta,normal)-.5*self.gap,0.)
                    push[~movable[ids]]=0.
                    self.x[ids]+=normal*push[:,None]
                for c in self.constraints:c.project(self.x)
                if iteration in (0,self.iterations-1):self._limit_extension()
                self.sew.project(self.x)
                self.x[held]=self.targets[held]
            self._self_contact(old,w)
            self.sew.project(self.x)
            contact=self._body_contact(old,movable)
            ordered=self._ordered_radial_contact(movable)
            self.v=(self.x-old)/dt
            if contact is not None:
                ids,normals=contact
                self.body_planes=(ids,normals,self.x[ids]) if len(ids) else None
                self.v[ids]-=normals*dot(self.v[ids],normals)[:,None]
            if len(ordered):self.v[ordered]*=.20
            self.v[~movable]=0
        if not np.isfinite(self.x).all() or np.max(np.abs(self.x))>3+float(np.max(np.abs(self.start))):
            raise RuntimeError('CPU cloth exceeded safe position range')
        self.steps+=1
        if self.schedule and self.layer_index+1<len(self.schedule):
            age=self.steps-self.entered
            window=max(1,round(.1*self.fps))
            if self.cfg.get('nedo_wait_fit') and age%window==0:
                now=self.x[self.vlevel==self.schedule[self.layer_index]].copy()
                if self.reference is not None:
                    speed=float(np.quantile(np.linalg.norm(now-self.reference,axis=1),.95))*self.fps/window
                    sewn=self.seams[self.active[self.seams].all(axis=1)]
                    gap=np.linalg.norm(self.x[sewn[:,0]]-self.x[sewn[:,1]],axis=1)*1000
                    peak=float(gap.max()) if len(gap) else 0.
                    self.calm=self.calm+1 if speed<=.10 and peak<=12 and not self.grabbing else 0
                    self.transitions[-1].update(speed95_m_s=speed,seam_max_mm=peak,settled=self.calm>=3)
                self.reference=now
            self.advance=(age>=self.delay and (not self.cfg.get('nedo_wait_fit') or self.calm>=3)
                         and perf_counter()-self.entered_at>=float(self.cfg.get('nedo_live_seconds',0.)))
            if self.cfg.get('nedo_wait_fit') and age>self.delay+round(5*self.fps) and not self.advance and not self.grabbing:
                raise RuntimeError('CPU 当前层未稳定，未放出下一层。请检查缝线、摆放和碰撞。')
        return self.x.astype(np.float32)
    def close(self):pass
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
