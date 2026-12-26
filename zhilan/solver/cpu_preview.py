# SPDX-License-Identifier: GPL-3.0-or-later
"""Portable, NumPy-only XPBD cloth preview. No OpenCL, DLL, or bpy dependency.

The interface matches the live file worker, not NeDO's internal GPU state.
All positions are in metres; original pattern coordinates are in millimetres.
CPU mode is a separate approximate physical model, not NeDO on the CPU.
"""
from time import perf_counter
import math
import numpy as np

EPS = 1.e-12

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
    v=(cc*dot(ap,ab)-bb*dot(ap,ac))/np.maximum(den,EPS)
    w=(aa*dot(ap,ac)-bb*dot(ap,ab))/np.maximum(den,EPS)
    u=1-v-w
    valid=(den>EPS)&(u>=0)&(v>=0)&(w>=0)
    q=a+v[...,None]*ab+w[...,None]*ac
    bary=np.stack((u,v,w),axis=-1)
    ds=np.where(valid,dot(p-q,p-q),np.inf)
    for i,j,x,y in ((0,1,a,b),(1,2,b,c),(2,0,c,a)):
        d=y-x
        f=np.clip(dot(p-x,d)/np.maximum(dot(d,d),EPS),0,1)
        z=x+f[...,None]*d
        dist=dot(p-z,p-z)
        better=dist<ds
        q=np.where(better[...,None],z,q)
        weights=np.zeros_like(bary);weights[...,i]=1-f;weights[...,j]=f
        bary=np.where(better[...,None],weights,bary)
        ds=np.minimum(ds,dist)
    return q,bary,ds

class TriangleTree:
    """Median AABB tree. Leaf queries are vectorized and never allocate N×all faces."""
    def __init__(self, v, faces):
        self.faces=faces
        self.xyz=v[faces]
        self.norm=np.cross(self.xyz[:,1]-self.xyz[:,0],self.xyz[:,2]-self.xyz[:,0])
        lengths=np.linalg.norm(self.norm,axis=1)
        self.norm/=np.maximum(lengths[:,None],EPS)
        self.lo=self.xyz.min(axis=1); self.hi=self.xyz.max(axis=1)
        self.center=(self.lo+self.hi)*.5
        self.root=self.build(np.flatnonzero(lengths>EPS)) if len(faces) and np.any(lengths>EPS) else None
    def build(self, ids):
        lo=self.lo[ids].min(axis=0);hi=self.hi[ids].max(axis=0)
        if len(ids)<=8:return lo,hi,ids,None
        axis=int(np.argmax(np.ptp(self.center[ids],axis=0)))
        ids=ids[np.argsort(self.center[ids,axis],kind='stable')]
        m=len(ids)//2
        return lo,hi,self.build(ids[:m]),self.build(ids[m:])
    def nearest(self, p, radius, vertex_ids=None, excluded=None, n=0):
        m=len(p);d2=np.full(m,radius*radius);which=np.full(m,-1,dtype=np.int32)
        nearest=np.zeros_like(p);weights=np.zeros((m,3))
        def visit(node,rows):
            if node is None or not len(rows):return
            lo,hi,left,right=node
            delta=np.maximum(np.maximum(lo-p[rows],p[rows]-hi),0)
            rows=rows[dot(delta,delta)<=d2[rows]]
            if not len(rows):return
            if right is not None:
                visit(left,rows);visit(right,rows);return
            for off in range(0,len(rows),4096):
                rr=rows[off:off+4096]
                q,bary,dd=closest_pair(p[rr,None],self.xyz[left][None])
                if excluded is not None:
                    key=vertex_ids[rr,None,None].astype(np.int64)*n+self.faces[left][None]
                    at=np.searchsorted(excluded,key)
                    bad=(at<len(excluded))&(excluded[np.minimum(at,len(excluded)-1)]==key)
                    dd[np.any(bad,axis=-1)]=np.inf
                j=dd.argmin(axis=1);i=np.arange(len(rr))
                take=dd[i,j]<d2[rr]
                r=rr[take];ij=i[take];jj=j[take]
                d2[r]=dd[ij,jj];which[r]=left[jj]
                nearest[r]=q[ij,jj];weights[r]=bary[ij,jj]
        visit(self.root,np.arange(m))
        return which,nearest,weights,d2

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
    bend=np.array([sorted(v) for v in edges.values() if len(v)==2 and v[0]!=v[1]],np.int32).reshape(-1,2)
    return e,bend

class Constraints:
    def __init__(self, pairs, rest, compliance):
        self.pairs=pairs
        self.rest=np.asarray(rest,float)
        self.compliance=np.broadcast_to(np.asarray(compliance,float),self.rest.shape).copy()
        self.colors=edge_groups(pairs)
        self.lam=np.zeros(len(pairs))
    def project(self,x,w,dt,active):
        for ids in self.colors:
            ids=ids[active[self.pairs[ids]].all(axis=1)]
            a,b=self.pairs[ids].T
            d=x[a]-x[b];ln=np.linalg.norm(d,axis=1)
            alpha=self.compliance[ids]/(dt*dt)
            denom=w[a]+w[b]+alpha
            dl=-(ln-self.rest[ids]+alpha*self.lam[ids])/np.maximum(denom,EPS)
            dl=np.where((denom>EPS)&(ln>EPS),dl,0.)
            self.lam[ids]+=dl
            off=d*(dl/np.maximum(ln,EPS))[:,None]
            x[a]+=off*w[a,None]; x[b]-=off*w[b,None]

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
        edges,bend=topology(self.faces)
        rest=lambda z: np.linalg.norm(ref[z[:,0]]-ref[z[:,1]],axis=1)
        defs=cfg.get('fabric_pieces') or {}
        density=np.array([float(defs.get(name,{}).get('rho',cfg.get('density',.1))) for name in self.names])
        bendk=np.array([float(defs.get(name,{}).get('D',(cfg.get('mi') or {}).get('D',2e-6))) for name in self.names])
        if not np.isfinite(density).all() or not np.isfinite(bendk).all() or np.any(density<=0) or np.any(bendk<0):
            raise ValueError('Invalid fabric parameters')
        # Lumped area mass normalized for stable XPBD compliance across resolutions.
        t=ref[self.faces];u,v=t[:,1]-t[:,0],t[:,2]-t[:,0]
        area=.5*np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]) if ref.shape[1]==2 else .5*np.linalg.norm(np.cross(u,v),axis=1)
        if np.any(area<=EPS):raise ValueError('Degenerate cloth triangles')
        mass=np.zeros(n)
        np.add.at(mass,self.faces.ravel(),np.repeat(area*density[self.part[self.faces[:,0]]]/3,3))
        if np.any(mass<=EPS):raise ValueError('Garment has isolated vertices')
        self.mass_inv=np.median(mass)/mass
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
        self.edges=Constraints(edges,paper_rest,1.e-8)
        self.base_lengths=self.edges.rest.copy()
        scale=np.clip(bendk[self.part[bend[:,0]]]/2.e-6,.16,9.) if len(bend) else np.empty(0)
        self.bend=Constraints(bend,rest(bend),.00018/scale)
        self.base_bend_lengths=self.bend.rest.copy()
        self.sew=Constraints(self.seams,np.zeros(len(self.seams)),1.e-10)
        self.constraints=(self.edges,self.bend,self.sew)
        self.elastic_edges=[dict(e) for e in cfg.get('elastic',[]) if e.get('line')]
        self.elastic_whole={e['piece']:dict(e) for e in cfg.get('elastic',[]) if not e.get('line')}
        self.elastic_target=self.base_lengths.copy()
        self._elastic()
        body=points(avatar['body_co'],3,'Avatar')
        tri=indices(avatar['body_tri'],len(body),3,'Avatar triangles')
        self.body=TriangleTree(body,tri) if len(tri) else None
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
                    take,direction=band_faces(centers[ids]*1000.,e['line'],float(e.get('w',10.)))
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
    def params(self, live):
        if 'gravity' in live:self.gravity_on=bool(live['gravity'])
        if 'nedo_stabilize' in live:self.damping=3.5 if live['nedo_stabilize'] else 1.2
        if 'frozen' in live:
            new=set(live['frozen']);added=new-self.frozen
            held=np.isin(self.part,[i for i,n in enumerate(self.names) if n in added])
            self.targets[held]=self.x[held];self.frozen=new
        if live.get('elastic') is not None:
            self.elastic_whole={name:dict(self.elastic_whole.get(name,{}),piece=name,ratio=float(r))
                               for name,r in live['elastic'].items() if name in self.names and float(r)!=1.}
            self._elastic()
    def grab(self, data):
        if not data:self.grabbing=None;self.grab_origin=None;return
        if data.get('stroke'):
            center,direction=points([data['center'],data['view']],3,'Brush')
            radius=float(np.clip(data['radius'],.001,.5))
            dist=np.linalg.norm(self.x-center,axis=1)
            ids=np.flatnonzero((dist<radius)&self.active)
            target=self.x[ids]+direction*(np.maximum(0,1-dist[ids]**2/radius**2)**2*min(.01,.15*radius)*float(np.clip(data['strength'],-1,1)))[:,None]
            self.grabbing=(ids,target,.25);self.grab_origin=None;return
        ids=np.unique(indices(np.asarray(data['verts']).reshape(-1,1),len(self.x),1,'Grab').ravel())
        ids=ids[self.active[ids]]
        if not len(ids):self.grabbing=None;return
        target=points([data['target']],3,'Grab target')[0]
        if self.grab_origin is None or self.grab_origin[0]!=data.get('id'):
            origin=np.asarray(data.get('origin',self.x[ids].mean(axis=0)),float)
            self.grab_origin=(data.get('id'),self.x-origin)
        strength=float(np.clip(data.get('strength',1.),.1,5.))
        self.grabbing=(ids,target+self.grab_origin[1][ids],min(.9,.2*strength))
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
        if self.body is None or not len(ids):return np.empty(0,np.int32)
        radius=max(self.gap*4,.006,self.recovery,float(np.linalg.norm(self.x[ids]-old[ids],axis=1).max())+self.gap)
        face,q,_,d2=self.body.nearest(self.x[ids],radius)
        use=face>=0
        ids=ids[use];q=q[use];face=face[use];d2=d2[use]
        normal=self.body.norm[face]
        signed=dot(self.x[ids]-q,normal)
        hit=(signed<self.gap)&((signed<0)|(d2<self.gap*self.gap))
        ids=ids[hit];q=q[hit];normal=normal[hit]
        self.x[ids]=q+self.gap*normal
        return ids
    def _self_contact(self,old,w):
        ids=np.flatnonzero(w>0)
        f=self.faces[self.active[self.faces].all(axis=1)]
        if not len(ids) or not len(f):return
        tree=TriangleTree(self.x,f)
        radius=max(self.self_gap*1.5, min(.008,float(np.linalg.norm(self.x[ids]-old[ids],axis=1).max())+self.self_gap))
        fi,q,bary,d2=tree.nearest(self.x[ids],radius,ids,self.excluded,len(self.x))
        hit=fi>=0
        ids,fi,q,bary,d2=ids[hit],fi[hit],q[hit],bary[hit],d2[hit]
        if not len(ids):return
        tri=f[fi];normal=tree.norm[fi]
        prevq=np.einsum('ij,ijk->ik',bary,old[tri])
        side=np.where(dot(old[ids]-prevq,normal)>=0,1.,-1.)
        normal*=side[:,None]
        signed=dot(self.x[ids]-q,normal)
        hit=(d2<self.self_gap**2)|(signed<0)
        ids,tri,bary,normal,signed=ids[hit],tri[hit],bary[hit],normal[hit],signed[hit]
        if not len(ids):return
        denom=w[ids]+np.sum(w[tri]*bary**2,axis=1)
        correction=normal*(np.maximum(0,self.self_gap-signed)/np.maximum(denom,EPS))[:,None]
        accum=np.zeros_like(self.x);count=np.zeros(len(self.x))
        np.add.at(accum,ids,correction*w[ids,None]);np.add.at(count,ids,1)
        for k in range(3):
            np.add.at(accum,tri[:,k],-correction*(bary[:,k]*w[tri[:,k]])[:,None]);np.add.at(count,tri[:,k],w[tri[:,k]]>0)
        self.x+=accum/np.maximum(count[:,None],1)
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
        dt=self.dt
        # Ramp rest-length changes; never mutate source chart or vertex order.
        self.edges.rest+=(self.elastic_target-self.edges.rest)*.2
        self.bend.rest+=(self.elastic_bend_target-self.bend.rest)*.2
        for _ in range(self.substeps):
            old=self.x.copy()
            self.v[movable]*=math.exp(-self.damping*dt)
            if self.gravity_on:self.v[movable,2]-=self.gravity*dt
            self.x[movable]+=self.v[movable]*dt
            if self.support:self.x[movable]+=(self.start[movable]-self.x[movable])*min(.3,120*self.support*dt*dt)
            for c in self.constraints:c.lam.fill(0)
            for _ in range(self.iterations):
                if self.grabbing:
                    ids,target,strength=self.grabbing; free=movable[ids]
                    self.x[ids[free]]+=(target[free]-self.x[ids[free]])*strength
                for c in self.constraints:c.project(self.x,w,dt,self.active)
                self.x[held]=self.targets[held]
            self._self_contact(old,w)
            contact=self._body_contact(old,movable)
            ordered=self._ordered_radial_contact(movable)
            self.v=(self.x-old)/dt
            if len(contact):self.v[contact]*=.20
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
