"""Rest geometry, topology, hinges, tetrahedra, and contact filter rings (zero external deps)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .native_bridge import require_native_backend


@dataclass
class ClothModel:
    rest: np.ndarray              # (N, 3) float32 (Y-up)
    faces: np.ndarray             # (F, 3) int32
    edges: np.ndarray             # (E, 2) int32
    bending_indices: np.ndarray   # (H, 4) int32  [opp0, opp1, shared0, shared1]
    hinge_length: np.ndarray      # (H,) float32
    dm_inverse: np.ndarray        # (F, 2, 2) float32
    face_area: np.ndarray         # (F,) float32
    vertex_area: np.ndarray       # (N,) float32
    rest_edge_length: np.ndarray  # (E,) float32
    pinned: np.ndarray            # (N,) bool
    vt_filter: np.ndarray         # sorted int64 keys v * F + f
    ee_filter: np.ndarray         # sorted int64 keys e0 * E + e1
    stitch_indices: np.ndarray    # (S, 3) int32  [v_i, v_j, v_k]
    stitch_ratios: np.ndarray     # (S,) float32
    vertex_density: np.ndarray | None = None  # optional (N,) per-vertex density for multi-layer cloth
    hinge_edge_ke: np.ndarray | None = None   # optional (H,) per-hinge bending stiffness for multi-layer cloth
    is_volumetric: bool = False
    hinge_faces: np.ndarray | None = None     # (H, 2) incident faces in opposite-vertex order
    hinge_heights: np.ndarray | None = None   # (H, 2) reference triangle altitudes in metres
    hinge_kappa_y: np.ndarray | None = None   # (H,) reference yield curvature, 1/m
    cloth_face_mat: np.ndarray | None = None  # (F, 3) NeDO orthotropic preview [-warp, weft, shear]


@dataclass
class TetModel:
    rest: np.ndarray              # (N, 3) float32 (Y-up)
    tets: np.ndarray              # (T, 4) int32
    faces: np.ndarray             # (F_surf, 3) int32 outward surface triangles
    edges: np.ndarray             # (E_surf, 2) int32 surface edges
    graph_edges: np.ndarray       # (E_tet, 2) int32 all tet edges for GNN
    tet_dm_inverse: np.ndarray    # (T, 3, 3) float32
    tet_volume: np.ndarray        # (T,) float32
    vertex_volume: np.ndarray     # (N,) float32
    rest_edge_length: np.ndarray  # (E_surf,) float32
    pinned: np.ndarray            # (N,) bool
    vt_filter: np.ndarray         # sorted int64 keys
    ee_filter: np.ndarray         # sorted int64 keys
    # Optional barycentric skinning from tet cage to original high-res Blender surface mesh
    skin_tets: np.ndarray | None = None     # (N_bound, 4) cage vertex ids
    skin_weights: np.ndarray | None = None  # (N_bound, 4) barycentric weights
    is_volumetric: bool = True
    influence: np.ndarray | None = None     # (N_orig,) optional surface simulation weights
    skin_indices: np.ndarray | None = None  # sparse binding rows -> original surface indices
    skin_islands: np.ndarray | None = None  # connected mask component per bound row
    island_spans: list[tuple[slice, slice]] | None = None  # vertex and tet ranges


@dataclass
class HybridModel:
    """Unified multi-physics model coupling 0+ Cloth meshes and 0+ Volumetric Soft Body tet meshes."""
    rest: np.ndarray                         # (N, 3) float32 (Y-up), [0..N_cloth)=Cloth, [N_cloth..N)=SoftBody
    num_cloth_verts: int
    num_cloth_faces: int
    faces: np.ndarray                        # (F_all, 3) int32: cloth faces first, then softbody boundary faces
    edges: np.ndarray                        # (E_all, 2) int32: all collision surface edges
    graph_edges: np.ndarray                  # (E_g, 2) int32: cloth edges + tet graph edges for GNN
    # Cloth elasticity (length num_cloth_faces / H / S)
    dm_inverse: np.ndarray                   # (F_cloth, 2, 2) float32
    face_area: np.ndarray                    # (F_cloth,) float32
    cloth_face_mat: np.ndarray | None        # (F_cloth, 3) float32 [mu, bulk, slope]
    bending_indices: np.ndarray              # (H, 4) int32
    hinge_length: np.ndarray                 # (H,) float32
    hinge_edge_ke: np.ndarray | None         # (H,) float32
    stitch_indices: np.ndarray               # (S, 3) int32
    stitch_ratios: np.ndarray                # (S,) float32
    # Volumetric tetrahedral elasticity (length T)
    tets: np.ndarray                         # (T, 4) int32
    tet_dm_inverse: np.ndarray               # (T, 3, 3) float32
    tet_volume: np.ndarray                   # (T,) float32
    tet_lame: np.ndarray | None              # (T, 2) float32 [mu, lam]
    # Per-vertex properties (length N)
    vertex_area_or_vol: np.ndarray           # (N,) float32 (area for cloth, volume for tet)
    vertex_mass: np.ndarray                  # (N,) float32 (pre-multiplied by each body's density)
    rest_edge_length: np.ndarray             # (E_all,) float32
    pinned: np.ndarray                       # (N,) bool
    vt_filter: np.ndarray                    # sorted int64 keys v * F_all + f (strictly intra-body!)
    ee_filter: np.ndarray                    # sorted int64 keys e0 * E_all + e1 (strictly intra-body!)
    no_self_body: np.ndarray | None = None   # optional (N,) int32: >0 skips intra-body contacts for same tag
    is_hybrid: bool = True
    is_volumetric: bool = False


def mesh_topology(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique edges and dihedral hinge pairs from (F, 3) triangles."""
    faces = np.ascontiguousarray(faces, np.int32).reshape(-1, 3)
    edges = np.empty((faces.size, 2), np.int32)
    pairs = np.empty((faces.size//2, 2), np.int32)
    shared = np.empty_like(pairs)
    counts = np.empty(2, np.int32)
    if not require_native_backend().frame.topology(len(faces), faces, edges, pairs, shared, counts):
        raise MemoryError("无法建立面的邻接关系。")
    ne, nh = counts
    return edges[:ne], pairs[:nh], shared[:nh]


def _unique_edges(cells: np.ndarray) -> np.ndarray:
    if not len(cells):
        return np.empty((0, 2), dtype=np.int32)
    n = cells.shape[1]
    pairs = np.concatenate([cells[:, [i, j]] for i in range(n) for j in range(i + 1, n)], axis=0)
    pairs = np.sort(pairs, axis=1)
    # Fast unique rows via 64-bit packing
    packed = pairs[:, 0].astype(np.int64) * (int(cells.max()) + 2) + pairs[:, 1].astype(np.int64)
    _, idx = np.unique(packed, return_index=True)
    return np.ascontiguousarray(pairs[idx], dtype=np.int32)


def build_contact_filter_keys(
    faces: np.ndarray,
    edges: np.ndarray,
    num_vertices: int,
    rings: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy k-ring topological exclusion keys for VT and EE self-collision."""
    if rings <= 0 or len(faces) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Build vertex adjacency list
    adj: list[set[int]] = [{i} for i in range(num_vertices)]
    for u, v in edges.tolist():
        adj[u].add(v)
        adj[v].add(u)

    # Expand k-ring neighborhood (rings=1 -> 0-ring self only; rings=2 -> 1-ring neighbors)
    near: list[set[int]] = [set(s) if rings >= 2 else {i} for i, s in enumerate(adj)]
    for _ in range(max(rings - 2, 0)):
        next_near: list[set[int]] = []
        for s in near:
            expanded = set(s)
            for u in s:
                expanded.update(adj[u])
            next_near.append(expanded)
        near = next_near

    # Vertex-to-face and vertex-to-edge incidence
    v_faces: list[list[int]] = [[] for _ in range(num_vertices)]
    for f_id, (a, b, c) in enumerate(faces.tolist()):
        v_faces[a].append(f_id)
        v_faces[b].append(f_id)
        v_faces[c].append(f_id)

    v_edges: list[list[int]] = [[] for _ in range(num_vertices)]
    for e_id, (u, v) in enumerate(edges.tolist()):
        v_edges[u].append(e_id)
        v_edges[v].append(e_id)

    num_faces = len(faces)
    num_edges = len(edges)

    vt_keys: list[int] = []
    for v in range(num_vertices):
        excluded_f: set[int] = set()
        for nb in near[v]:
            excluded_f.update(v_faces[nb])
        base = v * num_faces
        for f_id in excluded_f:
            vt_keys.append(base + f_id)

    ee_keys: list[int] = []
    for e_id, (u, v) in enumerate(edges.tolist()):
        excluded_e: set[int] = set()
        for nb in near[u]:
            excluded_e.update(v_edges[nb])
        for nb in near[v]:
            excluded_e.update(v_edges[nb])
        excluded_e.discard(e_id)
        base = e_id * num_edges
        for other in excluded_e:
            ee_keys.append(base + other)

    vt_arr = np.sort(np.array(vt_keys, dtype=np.int64))
    ee_arr = np.sort(np.array(ee_keys, dtype=np.int64))
    return vt_arr, ee_arr


def _build_rest_safety_filter_keys(
    rest: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    rest_edge_length: np.ndarray,
    vt_existing: np.ndarray,
    ee_existing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exclude degenerate coincident rest seams & ultra-short (<4mm) 1-ring neighbors from SC."""
    num_verts = len(rest)
    num_faces = len(faces)
    num_edges = len(edges)
    if num_faces == 0 or num_edges == 0:
        return vt_existing, ee_existing

    # 1. Detect coincident/unmerged seam vertices (dist < 2e-4m in rest pose) in O(N)
    q = np.floor(rest.astype(np.float64) * 5000.0).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for vi, key in enumerate(map(tuple, q.tolist())):
        buckets[key].append(vi)
    coincident_groups = [g for g in buckets.values() if len(g) > 1]

    # 2. Detect ultra-short edges (< 4mm, e.g. UV sphere poles, 1mm solidified rims, dense corners)
    short_edge_ids = np.nonzero(rest_edge_length < 0.004)[0]
    if not coincident_groups and len(short_edge_ids) == 0:
        return vt_existing, ee_existing

    v_faces: list[list[int]] = [[] for _ in range(num_verts)]
    for f_id, (a, b, c) in enumerate(faces.tolist()):
        v_faces[a].append(f_id)
        v_faces[b].append(f_id)
        v_faces[c].append(f_id)

    v_edges: list[list[int]] = [[] for _ in range(num_verts)]
    for e_id, (u, v) in enumerate(edges.tolist()):
        v_edges[u].append(e_id)
        v_edges[v].append(e_id)

    vt_extra: list[int] = []
    ee_extra: list[int] = []

    # Exclude all incident pairs among coincident seam vertices (prevents Edge-Split / unmerged seam blast)
    for grp in coincident_groups:
        grp_faces: set[int] = set()
        grp_edges: set[int] = set()
        for v in grp:
            grp_faces.update(v_faces[v])
            grp_edges.update(v_edges[v])
        for v in grp:
            base = v * num_faces
            for f_id in grp_faces:
                vt_extra.append(base + f_id)
        ge_list = sorted(grp_edges)
        for idx_a, ea in enumerate(ge_list):
            base = ea * num_edges
            for eb in ge_list[idx_a + 1:]:
                ee_extra.append(base + eb)

    # Exclude 1-ring neighbors around ultra-short (<4mm) edges (prevents pole & solidified-rim explosion)
    if len(short_edge_ids) > 0:
        short_verts: set[int] = set()
        for e_id in short_edge_ids.tolist():
            u, v = int(edges[e_id, 0]), int(edges[e_id, 1])
            short_verts.add(u)
            short_verts.add(v)
        # Only expand to 1-ring of vertices touching short edges
        for v in short_verts:
            nbrs = {v}
            for e_id in v_edges[v]:
                nbrs.add(int(edges[e_id, 0]))
                nbrs.add(int(edges[e_id, 1]))
            ex_f: set[int] = set()
            ex_e: set[int] = set()
            for nb in nbrs:
                ex_f.update(v_faces[nb])
                ex_e.update(v_edges[nb])
            base_f = v * num_faces
            for f_id in ex_f:
                vt_extra.append(base_f + f_id)
            for ea in v_edges[v]:
                base_e = ea * num_edges
                for eb in ex_e:
                    if eb > ea:
                        ee_extra.append(base_e + eb)

    if vt_extra:
        vt_all = np.concatenate([vt_existing, np.array(vt_extra, dtype=np.int64)])
        vt_existing = np.ascontiguousarray(np.unique(vt_all), dtype=np.int64)
    if ee_extra:
        ee_all = np.concatenate([ee_existing, np.array(ee_extra, dtype=np.int64)])
        ee_existing = np.ascontiguousarray(np.unique(ee_all), dtype=np.int64)
    return vt_existing, ee_existing


def build_cloth_model(
    rest: np.ndarray,
    faces: np.ndarray,
    pinned: np.ndarray | None = None,
    stitches: tuple[np.ndarray, np.ndarray] | None = None,
    filter_rings: int = 0,
    vertex_density: np.ndarray | None = None,
    vertex_edge_ke: np.ndarray | None = None,
) -> ClothModel:
    """Precompute cloth rest geometry, Dm^-1, bending hinges, and contact filters."""
    rest = np.ascontiguousarray(rest, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int32).reshape(-1, 3)
    num_verts = len(rest)

    api = require_native_backend().frame
    area = np.empty(len(faces), np.float32)
    dm_inv = np.empty((len(faces), 2, 2), np.float32)
    vertex_area = np.empty(num_verts, np.float32)
    if rest.shape != (num_verts, 3) or not api.triangles(
            num_verts, len(faces), rest, faces, area, dm_inv, vertex_area):
        raise ValueError("布料网格无效。")

    edges, face_pairs, shared_edges = mesh_topology(faces)
    if len(face_pairs) > 0:
        bending_indices = np.empty((len(face_pairs), 4), np.int32)
        api.hinges(len(face_pairs), faces, face_pairs, shared_edges, bending_indices)
        hinge_length = api.edge_lengths(rest, shared_edges, 0.)
    else:
        bending_indices = np.empty((0, 4), dtype=np.int32)
        hinge_length = np.empty(0, dtype=np.float32)

    rest_edge_length = api.edge_lengths(rest, edges)

    if pinned is None:
        pinned_arr = np.zeros(num_verts, dtype=bool)
    else:
        pinned_arr = np.ascontiguousarray(pinned, dtype=bool)

    if stitches is not None and len(stitches[0]) > 0:
        stitch_indices = np.ascontiguousarray(stitches[0], dtype=np.int32).reshape(-1, 3)
        stitch_ratios = np.ascontiguousarray(stitches[1], dtype=np.float32).reshape(-1)
    else:
        stitch_indices = np.empty((0, 3), dtype=np.int32)
        stitch_ratios = np.empty(0, dtype=np.float32)

    vt_filter, ee_filter = build_contact_filter_keys(faces, edges, num_verts, filter_rings)
    vt_filter, ee_filter = _build_rest_safety_filter_keys(
        rest, faces, edges, rest_edge_length, vt_filter, ee_filter
    )

    v_dens = (
        np.ascontiguousarray(vertex_density, dtype=np.float32)
        if vertex_density is not None
        else None
    )
    h_ke = None
    if vertex_edge_ke is not None and len(bending_indices) > 0:
        v_ke = np.asarray(vertex_edge_ke, dtype=np.float32)
        h_ke = v_ke[bending_indices[:, 2:4]].mean(axis=1)

    return ClothModel(
        rest=rest,
        faces=faces,
        edges=edges,
        bending_indices=bending_indices,
        hinge_length=hinge_length,
        dm_inverse=dm_inv,
        face_area=area,
        vertex_area=vertex_area,
        rest_edge_length=rest_edge_length,
        pinned=pinned_arr,
        vt_filter=vt_filter,
        ee_filter=ee_filter,
        stitch_indices=stitch_indices,
        stitch_ratios=stitch_ratios,
        vertex_density=v_dens,
        hinge_edge_ke=h_ke,
        hinge_faces=face_pairs,
    )


def build_tet_model(
    rest: np.ndarray,
    tets: np.ndarray,
    pinned: np.ndarray | None = None,
    filter_rings: int = 0,
    skin_tets: np.ndarray | None = None,
    skin_weights: np.ndarray | None = None,
    contacts: bool = True,
) -> TetModel:
    """Precompute volumetric tetrahedral rest geometry, Dm^-1, and boundary surface."""
    rest = np.ascontiguousarray(rest, dtype=np.float32)
    tets = np.ascontiguousarray(tets, dtype=np.int32).reshape(-1, 4)
    num_verts = len(rest)

    api = require_native_backend().frame
    if rest.shape != (num_verts, 3):
        raise ValueError("笼形网格顶点无效。")
    tets = tets.copy()
    volume = np.empty(len(tets), np.float32)
    dm_inv = np.empty((len(tets), 3, 3), np.float32)
    vertex_volume = np.empty(num_verts, np.float32)
    count = api.tetrahedra(num_verts, len(tets), rest, tets, volume, dm_inv, vertex_volume)
    if count < 0:
        raise ValueError("四面体节点无效。")
    tets, volume, dm_inv = tets[:count], volume[:count], dm_inv[:count]

    # Outward boundary faces (belong to exactly 1 tetrahedron)
    all_faces = tets[:, [[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
    sorted_f = np.sort(all_faces, axis=1)
    stride = int(num_verts) + 2
    keys = (
        sorted_f[:, 0].astype(np.int64) * (stride * stride)
        + sorted_f[:, 1].astype(np.int64) * stride
        + sorted_f[:, 2].astype(np.int64)
    )
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    boundary = counts[inv] == 1
    faces = np.ascontiguousarray(all_faces[boundary], dtype=np.int32)
    edges = _unique_edges(faces) if len(faces) else np.empty((0, 2), dtype=np.int32)
    graph_edges = _unique_edges(tets)

    rest_edge_length = api.edge_lengths(rest, edges)

    pinned_arr = (
        np.zeros(num_verts, dtype=bool)
        if pinned is None
        else np.ascontiguousarray(pinned, dtype=bool)
    )

    if contacts:
        vt_filter, ee_filter = build_contact_filter_keys(faces, edges, num_verts, filter_rings)
        vt_filter, ee_filter = _build_rest_safety_filter_keys(
            rest, faces, edges, rest_edge_length, vt_filter, ee_filter
        )
        vt_filter, ee_filter = _build_tet_internal_filter_keys(
            tets, faces, edges, vt_filter, ee_filter
        )
    else:
        vt_filter = ee_filter = np.empty(0, np.int64)

    return TetModel(
        rest=rest,
        tets=tets,
        faces=faces,
        edges=edges,
        graph_edges=graph_edges,
        tet_dm_inverse=dm_inv,
        tet_volume=volume,
        vertex_volume=vertex_volume,
        rest_edge_length=rest_edge_length,
        pinned=pinned_arr,
        vt_filter=vt_filter,
        ee_filter=ee_filter,
        skin_tets=skin_tets,
        skin_weights=skin_weights,
    )


def _build_tet_internal_filter_keys(
    tets: np.ndarray,
    faces: np.ndarray,
    edges: np.ndarray,
    vt_existing: np.ndarray,
    ee_existing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exclude same-tet (apex, boundary_face) and opposite boundary-edge pairs so valid elastic squish never self-fights."""
    num_faces = len(faces)
    num_edges = len(edges)
    if len(tets) == 0 or num_faces == 0:
        return vt_existing, ee_existing

    face_map: dict[tuple[int, int, int], int] = {}
    for f_id, (a, b, c) in enumerate(faces.tolist()):
        t = (a, b, c) if a < b < c else tuple(sorted((a, b, c)))
        face_map[t] = f_id

    edge_map: dict[tuple[int, int], int] = {}
    for e_id, (u, v) in enumerate(edges.tolist()):
        edge_map[(u, v) if u < v else (v, u)] = e_id

    vt_extra: list[int] = []
    ee_extra: list[int] = []
    for a, b, c, d in tets.tolist():
        # 4 face-apex pairs of this tetrahedron
        for tri, apex in (((a, b, c), d), ((a, b, d), c), ((a, c, d), b), ((b, c, d), a)):
            key_t = tuple(sorted(tri))
            f_id = face_map.get(key_t)
            if f_id is not None:
                vt_extra.append(apex * num_faces + f_id)
        # 3 opposite edge pairs of this tetrahedron
        if num_edges > 0:
            for e1, e2 in (((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))):
                k1 = (e1[0], e1[1]) if e1[0] < e1[1] else (e1[1], e1[0])
                k2 = (e2[0], e2[1]) if e2[0] < e2[1] else (e2[1], e2[0])
                id1 = edge_map.get(k1)
                id2 = edge_map.get(k2)
                if id1 is not None and id2 is not None and id1 != id2:
                    lo, hi = (id1, id2) if id1 < id2 else (id2, id1)
                    ee_extra.append(lo * num_edges + hi)

    if vt_extra:
        vt_existing = np.ascontiguousarray(
            np.unique(np.concatenate([vt_existing, np.array(vt_extra, dtype=np.int64)])),
            dtype=np.int64,
        )
    if ee_extra:
        ee_existing = np.ascontiguousarray(
            np.unique(np.concatenate([ee_existing, np.array(ee_extra, dtype=np.int64)])),
            dtype=np.int64,
        )
    return vt_existing, ee_existing


def build_hybrid_model(
    cloth_parts: list[tuple],
    soft_parts: list[tuple],
) -> HybridModel:
    """Merge 0+ ClothModels and 0+ TetModels into ONE coupled HybridModel.

    Parameters
    ----------
    cloth_parts : list of (ClothModel, density, tri_ke, tri_ka, edge_ke[, allow_self])
    soft_parts  : list of (TetModel, tet_density, mu, lam[, allow_self])

    Every self-colliding body's intra-body vt_filter / ee_filter is remapped cleanly into the
    unified face/edge index space, while bodies with allow_self=False receive a distinct positive
    tag in no_self_body so intra-body contacts are skipped without blocking cross-body contacts.
    """
    from .energies import stretching_coefficients

    rest_list: list[np.ndarray] = []
    mass_list: list[np.ndarray] = []
    av_list: list[np.ndarray] = []
    pin_list: list[np.ndarray] = []

    face_list: list[np.ndarray] = []
    edge_list: list[np.ndarray] = []
    edge_len_list: list[np.ndarray] = []
    graph_edge_list: list[np.ndarray] = []

    dm_inv_list: list[np.ndarray] = []
    face_area_list: list[np.ndarray] = []
    cloth_mat_list: list[np.ndarray] = []
    hinge_list: list[np.ndarray] = []
    hinge_len_list: list[np.ndarray] = []
    hinge_ke_list: list[np.ndarray] = []
    stitch_idx_list: list[np.ndarray] = []
    stitch_rat_list: list[np.ndarray] = []

    tet_list: list[np.ndarray] = []
    tet_dm_list: list[np.ndarray] = []
    tet_vol_list: list[np.ndarray] = []
    tet_lame_list: list[np.ndarray] = []

    # (v_off, f_off, e_off, f_cnt, e_cnt, vt_filter_local, ee_filter_local)
    filter_records: list[tuple[int, int, int, int, int, np.ndarray, np.ndarray]] = []
    no_self_parts: list[np.ndarray] = []
    next_no_self_tag = 1

    v_off = 0
    f_off = 0
    e_off = 0

    for c_item in cloth_parts:
        if len(c_item) == 6:
            cm, dens, tri_ke, tri_ka, edge_ke, allow_self = c_item
        else:
            cm, dens, tri_ke, tri_ka, edge_ke = c_item
            allow_self = True
        nv = len(cm.rest)
        nf = len(cm.faces)
        ne = len(cm.edges)
        rest_list.append(cm.rest)
        av_list.append(cm.vertex_area)
        mass_list.append((cm.vertex_area * np.float32(dens)).astype(np.float32))
        pin_list.append(cm.pinned)

        if nf > 0:
            face_list.append(cm.faces + np.int32(v_off))
            dm_inv_list.append(cm.dm_inverse)
            face_area_list.append(cm.face_area)
            bulk, slope = stretching_coefficients(tri_ke, tri_ka)
            fm = np.empty((nf, 3), dtype=np.float32)
            fm[:, 0] = float(tri_ke)
            fm[:, 1] = float(bulk)
            fm[:, 2] = float(slope)
            cloth_mat_list.append(fm)
        if ne > 0:
            e_shifted = cm.edges + np.int32(v_off)
            edge_list.append(e_shifted)
            edge_len_list.append(cm.rest_edge_length)
            graph_edge_list.append(e_shifted)
        if len(cm.bending_indices) > 0:
            hinge_list.append(cm.bending_indices + np.int32(v_off))
            hinge_len_list.append(cm.hinge_length)
            hinge_ke_list.append(np.full(len(cm.bending_indices), float(edge_ke), dtype=np.float32))
        if len(cm.stitch_indices) > 0:
            stitch_idx_list.append(cm.stitch_indices + np.int32(v_off))
            stitch_rat_list.append(cm.stitch_ratios)

        if allow_self:
            no_self_parts.append(np.zeros(nv, dtype=np.int32))
            filter_records.append((v_off, f_off, e_off, nf, ne, cm.vt_filter, cm.ee_filter))
        else:
            no_self_parts.append(np.full(nv, next_no_self_tag, dtype=np.int32))
            next_no_self_tag += 1
        v_off += nv
        f_off += nf
        e_off += ne

    num_cloth_verts = v_off
    num_cloth_faces = f_off

    for s_item in soft_parts:
        if len(s_item) == 5:
            tm, t_dens, mu, lam, allow_self = s_item
        else:
            tm, t_dens, mu, lam = s_item
            allow_self = True
        nv = len(tm.rest)
        nf = len(tm.faces)
        ne = len(tm.edges)
        nt = len(tm.tets)
        rest_list.append(tm.rest)
        av_list.append(tm.vertex_volume)
        mass_list.append((tm.vertex_volume * np.float32(t_dens)).astype(np.float32))
        pin_list.append(tm.pinned)

        if nf > 0:
            face_list.append(tm.faces + np.int32(v_off))
        if ne > 0:
            edge_list.append(tm.edges + np.int32(v_off))
            edge_len_list.append(tm.rest_edge_length)
        if len(tm.graph_edges) > 0:
            graph_edge_list.append(tm.graph_edges + np.int32(v_off))
        if nt > 0:
            tet_list.append(tm.tets + np.int32(v_off))
            tet_dm_list.append(tm.tet_dm_inverse)
            tet_vol_list.append(tm.tet_volume)
            tl = np.empty((nt, 2), dtype=np.float32)
            tl[:, 0] = float(mu)
            tl[:, 1] = float(lam)
            tet_lame_list.append(tl)

        if allow_self:
            no_self_parts.append(np.zeros(nv, dtype=np.int32))
            filter_records.append((v_off, f_off, e_off, nf, ne, tm.vt_filter, tm.ee_filter))
        else:
            no_self_parts.append(np.full(nv, next_no_self_tag, dtype=np.int32))
            next_no_self_tag += 1
        v_off += nv
        f_off += nf
        e_off += ne

    total_faces = f_off
    total_edges = e_off

    vt_parts: list[np.ndarray] = []
    ee_parts: list[np.ndarray] = []
    for bv, bf, be, nf, ne, vtf, eef in filter_records:
        if len(vtf) > 0 and nf > 0 and total_faces > 0:
            v_loc = vtf // np.int64(nf)
            f_loc = vtf % np.int64(nf)
            vt_parts.append((v_loc + np.int64(bv)) * np.int64(total_faces) + (f_loc + np.int64(bf)))
        if len(eef) > 0 and ne > 0 and total_edges > 0:
            ea_loc = eef // np.int64(ne)
            eb_loc = eef % np.int64(ne)
            ee_parts.append((ea_loc + np.int64(be)) * np.int64(total_edges) + (eb_loc + np.int64(be)))

    vt_all = np.ascontiguousarray(np.sort(np.concatenate(vt_parts)), dtype=np.int64) if vt_parts else np.empty(0, dtype=np.int64)
    ee_all = np.ascontiguousarray(np.sort(np.concatenate(ee_parts)), dtype=np.int64) if ee_parts else np.empty(0, dtype=np.int64)
    no_self_all = (
        np.ascontiguousarray(np.concatenate(no_self_parts, axis=0), dtype=np.int32)
        if (next_no_self_tag > 1 and no_self_parts)
        else None
    )

    return HybridModel(
        rest=np.ascontiguousarray(np.concatenate(rest_list, axis=0), dtype=np.float32),
        num_cloth_verts=num_cloth_verts,
        num_cloth_faces=num_cloth_faces,
        faces=np.ascontiguousarray(np.concatenate(face_list, axis=0), dtype=np.int32) if face_list else np.empty((0, 3), dtype=np.int32),
        edges=np.ascontiguousarray(np.concatenate(edge_list, axis=0), dtype=np.int32) if edge_list else np.empty((0, 2), dtype=np.int32),
        graph_edges=np.ascontiguousarray(np.concatenate(graph_edge_list, axis=0), dtype=np.int32) if graph_edge_list else np.empty((0, 2), dtype=np.int32),
        dm_inverse=np.ascontiguousarray(np.concatenate(dm_inv_list, axis=0), dtype=np.float32) if dm_inv_list else np.empty((0, 2, 2), dtype=np.float32),
        face_area=np.ascontiguousarray(np.concatenate(face_area_list, axis=0), dtype=np.float32) if face_area_list else np.empty(0, dtype=np.float32),
        cloth_face_mat=np.ascontiguousarray(np.concatenate(cloth_mat_list, axis=0), dtype=np.float32) if cloth_mat_list else None,
        bending_indices=np.ascontiguousarray(np.concatenate(hinge_list, axis=0), dtype=np.int32) if hinge_list else np.empty((0, 4), dtype=np.int32),
        hinge_length=np.ascontiguousarray(np.concatenate(hinge_len_list, axis=0), dtype=np.float32) if hinge_len_list else np.empty(0, dtype=np.float32),
        hinge_edge_ke=np.ascontiguousarray(np.concatenate(hinge_ke_list, axis=0), dtype=np.float32) if hinge_ke_list else None,
        stitch_indices=np.ascontiguousarray(np.concatenate(stitch_idx_list, axis=0), dtype=np.int32) if stitch_idx_list else np.empty((0, 3), dtype=np.int32),
        stitch_ratios=np.ascontiguousarray(np.concatenate(stitch_rat_list, axis=0), dtype=np.float32) if stitch_rat_list else np.empty(0, dtype=np.float32),
        tets=np.ascontiguousarray(np.concatenate(tet_list, axis=0), dtype=np.int32) if tet_list else np.empty((0, 4), dtype=np.int32),
        tet_dm_inverse=np.ascontiguousarray(np.concatenate(tet_dm_list, axis=0), dtype=np.float32) if tet_dm_list else np.empty((0, 3, 3), dtype=np.float32),
        tet_volume=np.ascontiguousarray(np.concatenate(tet_vol_list, axis=0), dtype=np.float32) if tet_vol_list else np.empty(0, dtype=np.float32),
        tet_lame=np.ascontiguousarray(np.concatenate(tet_lame_list, axis=0), dtype=np.float32) if tet_lame_list else None,
        vertex_area_or_vol=np.ascontiguousarray(np.concatenate(av_list, axis=0), dtype=np.float32),
        vertex_mass=np.ascontiguousarray(np.concatenate(mass_list, axis=0), dtype=np.float32),
        rest_edge_length=np.ascontiguousarray(np.concatenate(edge_len_list, axis=0), dtype=np.float32) if edge_len_list else np.empty(0, dtype=np.float32),
        pinned=np.ascontiguousarray(np.concatenate(pin_list, axis=0), dtype=bool),
        vt_filter=vt_all,
        ee_filter=ee_all,
        no_self_body=no_self_all,
    )
