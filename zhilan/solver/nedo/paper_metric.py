# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO membrane coordinates in the original paper chart, before seam merging.
Only precomputation lives here. The actual solve remains entirely on the GPU.
"""
import numpy as np

def apply_paper_metric(backend, scene, faces, mapping, model, *, static=None):
    if 'flat' not in scene:
        raise ValueError('缺少二维纸样，请关闭「纸样原长」。')
    uv=np.asarray(scene['flat'],dtype=np.float64)
    if uv.shape!=(len(mapping.forward),2) or not np.isfinite(uv).all():
        raise ValueError('无法读取纸样坐标，请重新生成版型。')
    # Translation before float32 conversion preserves sub-mm edges in distant charts.
    paper=np.zeros((len(uv),3),np.float32)
    paper[:,:2]=(uv-uv.mean(axis=0))*.001
    area=np.empty_like(model.face_area)
    dm=np.empty_like(model.dm_inverse)
    weights=np.empty(len(uv),np.float32)
    faces=np.ascontiguousarray(faces,np.int32)
    if not backend.frame.triangles(len(paper),len(faces),paper,faces,area,dm,weights):
        raise ValueError('纸样三角形索引无效，请检查裁片。')
    if not np.isfinite(dm).all() or not np.isfinite(area).all() or (area<=1.e-10).any():
        raise ValueError('纸样含退化三角形，请检查短边或关闭「纸样原长」。')
    # Bound the condition of the *initial* strain, without changing authored lengths.
    # 2x2 F = D3 @ inv(Dpaper). Use Frobenius norms of F and F^-1;
    # for a 2x2 matrix, norm(inv(F))=norm(F)/abs(det(F)).
    initial=model.dm_inverse
    a,b,c,d=initial.reshape(-1,4).T
    det=a*d-b*c
    if not np.isfinite(det).all() or (np.abs(det)<1.e-10).any():
        raise ValueError('起始三维形状含塌缩三角形，请重新摆放。')
    i,j,k,l=dm.reshape(-1,4).T
    norm2=((d*i-b*k)**2+(d*j-b*l)**2+(a*k-c*i)**2+(a*l-c*j)**2)
    unsafe=norm2 > 16.*np.minimum(det**2,(i*l-j*k)**2)
    if static is not None:
        # Immutable assembly anchors supply collisions and stitch endpoints.
        # Their folded surfaces cannot relax. Keep their current 3D metric
        # locally, without relaxing the strain limit for any moving triangle.
        held = static[faces].all(axis=1)
        dm[held] = initial[held]
        area[held] = model.face_area[held]
        unsafe &= ~held
    if np.any(unsafe):
        raise ValueError(f'有 {int(unsafe.sum())} 个三角形的初始拉伸或压缩过大。请调整摆放，或关闭「纸样原长」沿用三维形状。')
    model.dm_inverse[:]=dm
    model.face_area[:]=area
    # Accumulate areas from both sides of a welded seam. A single welded 3D
    # vertex can represent separate paper points and must not share their UV.
    if static is not None:
        # Static faces retain their 3D area. Rebuild the lumped areas from
        # that same mixed metric before resolving per-vertex densities.
        model.vertex_area[:] = np.bincount(mapping.faces.ravel(), weights=np.repeat(area/3., 3),
                                           minlength=len(mapping.x))
        # Match nf_triangles for isolated or very small vertices.
        np.maximum(model.vertex_area, 1.e-8, out=model.vertex_area)
    else:
        model.vertex_area[:]=np.bincount(mapping.forward,weights=weights,minlength=len(mapping.x))
