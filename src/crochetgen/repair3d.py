"""Make an open or broken 3D model into one closed surface, without a 3D program.

Many downloaded models are not closed: a scan with gaps, a model cut open at the bottom,
cracks where parts were not joined, faces turned inside out, or pieces pushed into each
other. Amigurumi needs one closed surface, so ``make_closed`` repairs the model in two
stages, and keeps the model's own surface wherever it has one:

1. Patch the holes. Cracks between vertices that should be one are welded, faces are
   turned to agree, and each hole is filled with a patch whose shape continues the
   surface around it smoothly (it minimises bending, as in Liepa 2003). The rest of the
   model is untouched.
2. Rebuild, when the holes cannot be patched (edges shared by three or more faces, faces
   that cannot be made to agree, overlapping pieces). The model is turned into small
   cubes, gaps are bridged, the inside is filled, and a new surface is wrapped around it
   and pulled back onto the model's own surface wherever that is near.

Both stages measure how much of the final surface was guessed (not on the model), so
the app can warn when a large part of the shape was made up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

# warnings that contain this are shown to the user as an alert, not only in the report
GUESS_ALERT = "the pattern may not match the model there"

# above these shares of the surface a repair is called large
BIG_TOTAL = 0.05
BIG_ONE = 0.04


@dataclass
class Repair:
    holes: int = 0  # holes patched in stage 1
    rebuilt: bool = False  # stage 2 was needed
    detail: float = 0.0  # size of the cubes used to rebuild, in the model's units
    guessed: float = 0.0  # share of the final surface area that is not on the model
    largest: float = 0.0  # share of the largest single guessed region
    regions: int = 0  # guessed regions
    notes: list[str] = field(default_factory=list)

    @property
    def big(self) -> bool:
        return self.guessed > BIG_TOTAL or self.largest > BIG_ONE

    def messages(self) -> list[str]:
        out = list(self.notes)
        pct = f"{100 * self.guessed:.0f}%" if self.guessed >= 0.005 else "less than 1%"
        if self.rebuilt:
            out.append(f"the model was not one clean closed surface (gaps, overlapping parts or faces "
                       f"turned the wrong way), so it was rebuilt as one closed surface; "
                       f"{pct} of it had to be filled in")
        elif self.holes:
            out.append(f"{self.holes} hole(s) in the model were closed ({pct} of the surface was filled in)")
        if self.big:
            out.append(f"large parts of the model were missing and were guessed (about {100 * self.guessed:.0f}% "
                       f"of the surface, the largest gap {100 * self.largest:.0f}%), so {GUESS_ALERT}. "
                       "Check the comparison picture, or close the model in a 3D tool for the best result")
        return out


# ------------------------------------------------------------------ entry point

def make_closed(mesh, *, rebuild: bool = False, target_faces: int = 80_000):
    """Return (closed trimesh, Repair). Raises ValueError when no closed shape can be found.

    ``rebuild``: go straight to stage 2 (for overlapping parts that must become one).
    ``target_faces``: about how many triangles a rebuilt surface gets.
    """
    rep = Repair()
    mesh = mesh.copy()
    if rebuild:
        return _rebuild(mesh, rep, target_faces), rep
    if mesh.is_watertight and mesh.is_winding_consistent:
        return mesh, rep
    stage1 = _patch_holes(mesh, rep)
    if stage1 is not None:
        return stage1, rep
    # a few faces on edges shared by 3+ faces (fins, doubled faces): drop them and patch the gap
    trimmed = _drop_nonmanifold(mesh)
    if trimmed is not None:
        stage1 = _patch_holes(trimmed, rep)
        if stage1 is not None:
            rep.notes.append("faces where the model was tangled (one edge shared by three or more faces) were removed")
            return stage1, rep
    rep.holes = 0
    rep.notes = []
    # patch what holes can be found first, so the rebuild has less to bridge; the patches
    # still count as guessed
    made_up = None
    try:
        V, F, patches = fill_holes(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64))
    except Exception:  # noqa: BLE001 - a tangled rim: the rebuild bridges it instead
        patches = []
    if patches:
        import trimesh

        mesh = trimesh.Trimesh(V, F, process=False)
        made_up = np.zeros(len(F), bool)
        made_up[np.concatenate(patches)] = True
    return _rebuild(mesh, rep, target_faces, made_up), rep


def weld_cracks(mesh, tol_share: float = 1e-4):
    """Join open-edge vertices closer than ``tol_share`` of the model's size (cracks left where
    parts of a model were exported separately). Returns (mesh, vertices joined)."""
    import trimesh

    edges = mesh.edges_sorted
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    open_v = np.unique(uniq[counts == 1])
    if len(open_v) < 2:
        return mesh, 0
    from scipy.spatial import cKDTree

    tol = tol_share * float(np.linalg.norm(mesh.extents))
    V = np.asarray(mesh.vertices)
    pairs = cKDTree(V[open_v]).query_pairs(tol, output_type="ndarray")
    if len(pairs) == 0:
        return mesh, 0
    # union-find over the pairs
    parent = np.arange(len(V))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    joined = 0
    for a, b in open_v[pairs]:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            joined += 1
    root = np.array([find(i) for i in range(len(V))])
    F = root[np.asarray(mesh.faces)]
    out = trimesh.Trimesh(V, F, process=False)
    out.update_faces(out.nondegenerate_faces())
    out.update_faces(out.unique_faces())
    out.remove_unreferenced_vertices()
    return out, joined


# ------------------------------------------------------------------ stage 1: patch holes

def _patch_holes(mesh, rep: Repair):
    import trimesh

    edges = mesh.edges_sorted
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if (counts > 2).any():
        return None  # an edge shared by 3+ faces: no consistent inside and outside
    trimesh.repair.fix_winding(mesh)
    if not mesh.is_winding_consistent:
        return None
    if mesh.is_watertight:  # only some faces were turned the wrong way
        return mesh
    V0 = np.asarray(mesh.vertices, float)
    F0 = np.asarray(mesh.faces, np.int64)
    V, F, patches = fill_holes(V0, F0)
    if not patches:
        return None
    out = trimesh.Trimesh(V, F, process=False)
    if not (out.is_watertight and out.is_winding_consistent):
        return None
    if out.volume < 0:
        out.invert()
    areas = out.area_faces
    total = areas.sum()
    shares = [areas[p].sum() / total for p in patches]
    rep.holes = len(patches)
    rep.regions = len(patches)
    rep.guessed = float(sum(shares))
    rep.largest = float(max(shares))
    return out


def _drop_nonmanifold(mesh, max_share: float = 0.01):
    """The mesh without the faces on edges shared by 3+ faces, when there are only a few."""
    E = mesh.edges_sorted
    uniq, inv, counts = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    bad_edge = counts[inv.ravel()] > 2
    if not bad_edge.any():
        return None
    bad_face = np.unique(mesh.edges_face[bad_edge])
    if len(bad_face) > max_share * len(mesh.faces):
        return None
    out = mesh.copy()
    keep = np.ones(len(mesh.faces), bool)
    keep[bad_face] = False
    out.update_faces(keep)
    out.remove_unreferenced_vertices()
    parts = out.split(only_watertight=False)
    if len(parts) > 1:
        out = parts[int(np.argmax([p.area for p in parts]))]
    return out


def boundary_loops(F: np.ndarray) -> list[list[int]]:
    """Each hole's rim as a list of vertices, walked against the direction of the triangles
    beside it, so that triangles added along it face the same way. A vertex where two holes
    touch is split between them."""
    directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(directed, axis=1)
    _, inv, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = directed[counts[inv.ravel()] == 1]
    out: dict[int, list[int]] = {}
    for a, b in bnd:
        out.setdefault(int(b), []).append(int(a))  # walk b -> a
    loops = []
    while out:
        start = next(iter(out))
        path = [start]
        pos = {start: 0}
        cur = start
        while cur in out:
            nxts = out[cur]
            nxt = nxts.pop()
            if not nxts:
                del out[cur]
            if nxt in pos:  # back at a vertex of this walk: that part is one hole
                i = pos[nxt]
                loop = path[i:]
                if len(loop) >= 3:
                    loops.append(loop)
                for v in loop[1:]:
                    del pos[v]
                path = path[: i + 1]
            else:
                pos[nxt] = len(path)
                path.append(nxt)
            cur = nxt
        # whatever is left of the walk is an open chain, which cannot be filled this way
    return loops


def fill_holes(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Fill each hole with rings of triangles shrinking to its centre (fewer vertices on the
    smaller rings, so the triangles stay about the size of the model's own), then shape the
    new vertices so the patch bends as little as possible and meets the surface smoothly.
    Returns (V, F, list of the new faces' indices for each hole)."""
    loops = boundary_loops(F)
    if not loops:
        return V, F, []
    e = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2)
    h = float(np.median(e))
    Vs, Fs, patches, free = [V], [F], [], []
    n_v, n_f = len(V), len(F)
    for loop in loops:
        loop = np.asarray(loop)
        P = V[loop]
        n = len(loop)
        c = P.mean(axis=0)
        r = float(np.linalg.norm(P - c, axis=1).mean())
        k = int(np.clip(round(r / max(h, 1e-12)), 1, 60))
        u_rim = np.arange(n) / n
        rings, params, new = [loop], [u_rim], []
        for j in range(1, k):
            t = j / k
            m = max(3, int(round(n * (1 - t))))
            u = np.arange(m) / m
            # points along the rim at these parameters, pulled toward the centre
            x = u * n
            i0 = np.floor(x).astype(int) % n
            i1 = (i0 + 1) % n
            w = (x - np.floor(x))[:, None]
            Q = P[i0] * (1 - w) + P[i1] * w
            new.append(Q * (1 - t) + c * t)
            rings.append(n_v + np.arange(m))
            params.append(u)
            n_v += m
        new.append(c[None])
        centre = n_v
        n_v += 1
        tris = []
        for A, ua, B, ub in zip(rings[:-1], params[:-1], rings[1:], params[1:]):
            tris += _zip_rings(A, ua, B, ub)
        last = rings[-1]
        tris += [(last[i], last[(i + 1) % len(last)], centre) for i in range(len(last))]
        T = np.array(tris, dtype=np.int64)
        Vs.append(np.concatenate(new))
        Fs.append(T)
        patches.append(np.arange(n_f, n_f + len(T)))
        free.append(np.arange(n_v - sum(len(q) for q in new), n_v))
        n_f += len(T)
    V2 = np.concatenate(Vs)
    F2 = np.concatenate(Fs).astype(np.int64)
    flat_area = _areas(V2, F2)
    free_all = np.arange(len(V), len(V2))
    out = _fair(V2, F2, free_all, order=2)
    # a patch that balloons (a rim that curls back on itself) is redone as a membrane
    areas = _areas(out, F2)
    redo = [i for i, p in enumerate(patches) if areas[p].sum() > 3 * flat_area[p].sum()]
    if redo:
        idx = np.concatenate([free[i] for i in redo])
        out[idx] = _fair(V2, F2, idx, order=1)[idx]
    return out, F2, patches


def _zip_rings(A, ua, B, ub):
    """Triangles between two closed rings of vertices with parameters in [0, 1)."""
    na, nb = len(A), len(B)
    i = j = 0
    out = []
    while i < na or j < nb:
        a_next = (i + 1) / na if i < na else np.inf
        b_next = (j + 1) / nb if j < nb else np.inf
        if a_next <= b_next:
            out.append((A[i % na], A[(i + 1) % na], B[j % nb]))
            i += 1
        else:
            out.append((A[i % na], B[(j + 1) % nb], B[j % nb]))
            j += 1
    return out


def _areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def _fair(V: np.ndarray, F: np.ndarray, free: np.ndarray, order: int = 2) -> np.ndarray:
    """Place the ``free`` vertices so the surface bends as little as possible (order 2:
    minimise the squared umbrella Laplacian) or is as tight as possible (order 1: each
    vertex at the average of its neighbours), the rest held where they are."""
    n = len(V)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg) - A).tocsr()
    is_free = np.zeros(n, bool)
    is_free[free] = True
    out = V.copy()
    if order == 1:
        Lu = L[free][:, free].tocsc()
        rhs = -(L[free][:, ~is_free] @ V[~is_free])
        solve = factorized(Lu)
    else:
        rows = np.unique(np.r_[free, A[free].indices])  # equations that touch a free vertex
        Lr = L[rows]
        Lu = Lr[:, free]
        Lk = Lr[:, ~is_free]
        M = (Lu.T @ Lu).tocsc() + sp.identity(len(free), format="csc") * 1e-10
        solve = factorized(M)
        rhs = -(Lu.T @ (Lk @ V[~is_free]))
    for d in range(3):
        out[free, d] = solve(np.ascontiguousarray(rhs[:, d]))
    return out


# ------------------------------------------------------------------ stage 2: rebuild

def _rebuild(mesh, rep: Repair, target: int, made_up: np.ndarray | None = None):
    """Stage 2. ``made_up``: faces of ``mesh`` that are patches, not the model's own surface."""
    import trimesh
    from scipy import ndimage

    from .mesh3d import Surface, closest_points

    ext = float(mesh.extents.max())
    # cubes small enough for detail, few enough for speed: the new surface gets about
    # 9 triangles per cube face it crosses
    pitch = float(np.clip(np.sqrt(9 * mesh.area / target), ext / 128, ext / 48))
    rep.rebuilt = True
    rep.detail = pitch
    # the model's own surface, cut finely enough to mark every cube it passes through
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    used = np.unique(F)
    remap = np.zeros(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    Vf, Ff, src = trimesh.remesh.subdivide_to_size(V, F, max_edge=pitch / 2, max_iter=16, return_index=True)
    Vf, Ff = np.asarray(Vf), np.asarray(Ff)
    made_up_f = np.zeros(len(Ff), bool) if made_up is None else np.asarray(made_up)[src]
    pad = 12
    lo = Vf.min(axis=0) - pad * pitch
    shape = np.ceil((Vf.max(axis=0) - lo) / pitch).astype(int) + pad + 1
    shell = np.zeros(shape, bool)
    ij = np.floor((Vf - lo) / pitch).astype(int)
    shell[ij[:, 0], ij[:, 1], ij[:, 2]] = True
    # bridge gaps: grow the shell, fill what it encloses, shrink back. Use the least growth
    # that encloses (nearly) all the volume more growth would: more growth also fills dents.
    ball = ndimage.generate_binary_structure(3, 1)
    grown = shell
    tried = []
    for k in range(1, 9):
        grown = ndimage.binary_dilation(grown, ball)
        filled = ndimage.binary_fill_holes(grown)
        inner = int(filled.sum() - grown.sum())
        tried.append((k, inner, filled))
    vols = np.array([t[1] for t in tried])
    if vols.max() <= 0:
        raise ValueError("the model does not enclose any space, even after bridging gaps "
                         f"{8 * pitch:.3g} units wide: it cannot be made into a closed shape. "
                         "Close it in a 3D tool (for example with a 'make solid' or 'close holes' command)")
    k, _, filled = next(t for t in tried if t[1] >= 0.8 * vols.max())
    solid = ndimage.binary_erosion(filled, ball, iterations=k, border_value=0)
    solid |= shell & ndimage.binary_dilation(solid, ball)  # keep the outer skin of thin parts
    lab, nlab = ndimage.label(solid)
    if nlab > 1:
        sizes = ndimage.sum(solid, lab, index=np.arange(1, nlab + 1))
        solid = lab == (1 + int(np.argmax(sizes)))
    solid = ndimage.binary_fill_holes(solid)
    field_ = ndimage.gaussian_filter(solid.astype(float), sigma=0.8)
    Vg, Fg = marching_tetrahedra(field_, 0.5)
    Vw = Vg * pitch + lo + 0.5 * pitch
    out = trimesh.Trimesh(Vw, Fg, process=False)
    parts = out.split(only_watertight=True)
    if len(parts) > 1:
        out = parts[int(np.argmax([p.area for p in parts]))]
    elif len(parts) == 1:
        out = parts[0]
    # pull the new surface onto the model's own surface wherever that is close
    # alternately even out the triangles and put the vertices back on the model, so that
    # snapping does not leave folds where two vertices land close together
    ref = Surface(Vf, Ff)
    tree = cKDTree(Vf[Ff].mean(axis=1))
    Fo = np.asarray(out.faces)
    Vn = np.asarray(out.vertices, float).copy()
    d, q = closest_points(Vn, ref, k=8, tree=tree)
    near = d < 1.5 * pitch
    avg = _umbrella(Fo, len(Vn))
    for _ in range(3):
        Vn[near] = q[near]
        Vn = avg(Vn)
        d, q, on = closest_points(Vn, ref, k=8, tree=tree, return_face=True)
    Vn[near] = q[near]
    model = near & ~made_up_f[on]  # vertices on the model's own surface
    far = np.flatnonzero(~near)
    if len(far):
        Vn = _relax(Vn, Fo, far)
    out = trimesh.Trimesh(Vn, Fo, process=False)
    if not (out.is_watertight and out.is_winding_consistent):  # pragma: no cover - marching tetrahedra are closed
        raise ValueError("the model could not be made into one closed surface")
    if out.volume < 0:
        out.invert()
    guessed_f = (~model)[Fo].all(axis=1)
    areas = out.area_faces
    total = areas.sum()
    rep.guessed = float(areas[guessed_f].sum() / total)
    if guessed_f.any():
        idx = np.flatnonzero(guessed_f)
        adj = out.face_adjacency
        keep = guessed_f[adj].all(axis=1)
        g = sp.coo_matrix((np.ones(keep.sum()), (adj[keep, 0], adj[keep, 1])), shape=(len(Fo), len(Fo)))
        _, comp = connected_components(g, directed=False)
        comp_area = np.bincount(comp[idx], weights=areas[idx])
        comp_area = comp_area[comp_area > 0]
        rep.largest = float(comp_area.max() / total)
        rep.regions = int((comp_area / total > 0.001).sum())
    return out


def _umbrella(F: np.ndarray, n: int):
    """Function moving every vertex to the average of its neighbours."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)[:, None]
    return lambda V: (A @ V) / deg


def _relax(V: np.ndarray, F: np.ndarray, free: np.ndarray, iters: int = 30) -> np.ndarray:
    """Smooth the guessed vertices between the ones on the model (umbrella averaging)."""
    n = len(V)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    Af = A[free]
    out = V.copy()
    for _ in range(iters):
        out[free] = (Af @ out) / deg[free, None]
    return out


# ------------------------------------------------------------------ marching tetrahedra

_CORNER = np.array([(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)])


def _tets():
    """Six tetrahedra per cube around its main diagonal (the same split in every cube, so the
    pieces of surface meet exactly across cube faces)."""
    out = []
    for a, b, _ in permutations(range(3)):
        ea, eb = np.eye(3, dtype=int)[a], np.eye(3, dtype=int)[b]
        out.append(np.array([[0, 0, 0], ea, ea + eb, [1, 1, 1]]))
    return out


def marching_tetrahedra(f: np.ndarray, iso: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed triangle surface where the grid values ``f`` cross ``iso`` (inside is above it).
    Vertices are in grid units; triangles face away from the inside. ``f`` must be below
    ``iso`` on its border."""
    nx, ny, nz = f.shape
    inside = f > iso
    cnt = sum(inside[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz].astype(np.int8) for dx, dy, dz in _CORNER)
    cubes = np.argwhere((cnt > 0) & (cnt < 8))
    flat = f.ravel()
    strides = np.array([ny * nz, nz, 1])
    edge_a, edge_b, tri_in, tri_out = [], [], [], []
    for tet in _tets():
        G = cubes[:, None, :] + tet[None]  # (m, 4, 3)
        ids = G @ strides
        ins = inside.ravel()[ids]
        code = ins @ np.array([1, 2, 4, 8])
        for c in range(1, 15):
            sel = code == c
            if not sel.any():
                continue
            bits = [(c >> i) & 1 for i in range(4)]
            inn = [i for i in range(4) if bits[i]]
            out = [i for i in range(4) if not bits[i]]
            I = ids[sel]
            if len(inn) in (1, 3):
                odd, rest = (inn[0], out) if len(inn) == 1 else (out[0], inn)
                pairs = [[(odd, r) for r in rest]]
            else:
                a, b = inn
                cc, d = out
                pairs = [[(a, cc), (a, d), (b, d)], [(a, cc), (b, d), (b, cc)]]
            ci = np.mean([G[sel][:, i] for i in inn], axis=0)
            co = np.mean([G[sel][:, i] for i in out], axis=0)
            for tri in pairs:
                edge_a.append(np.stack([I[:, p] for p, _ in tri], axis=1))
                edge_b.append(np.stack([I[:, q] for _, q in tri], axis=1))
                tri_in.append(ci)
                tri_out.append(co)
    ea = np.concatenate(edge_a)  # (t, 3) grid vertex on one end of each triangle corner's edge
    eb = np.concatenate(edge_b)
    lo_, hi_ = np.minimum(ea, eb), np.maximum(ea, eb)
    key = lo_.astype(np.int64) * flat.size + hi_
    uniq, inv = np.unique(key.ravel(), return_inverse=True)
    va, vb = uniq // flat.size, uniq % flat.size
    fa, fb = flat[va], flat[vb]
    t = np.clip((iso - fa) / np.where(fb == fa, 1e-12, fb - fa), 1e-3, 1 - 1e-3)
    pa = np.stack(np.unravel_index(va, f.shape), axis=1).astype(float)
    pb = np.stack(np.unravel_index(vb, f.shape), axis=1).astype(float)
    V = pa + t[:, None] * (pb - pa)
    F = inv.reshape(-1, 3)
    # face away from the inside
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    away = np.concatenate(tri_out) - np.concatenate(tri_in)
    flip = np.einsum("ij,ij->i", nrm, away) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F
