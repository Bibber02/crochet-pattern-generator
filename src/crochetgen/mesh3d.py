"""Surface geometry for full 3D models: cleanup, geodesic distance, distance lines.

``geodesic`` uses the heat method (Crane, Weischedel and Wardetzky, 2013): let heat
spread from the start point for a short time, keep only the direction it flows,
and recover the distance whose gradient has that direction. It works on any
closed triangle mesh and needs two sparse linear solves.

``level_loops`` cuts the surface where the distance equals a value: each round of
an amigurumi piece runs along one such line.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree


@dataclass
class Surface:
    V: np.ndarray  # (n, 3) vertices, cm
    F: np.ndarray  # (m, 3) faces, outward-facing
    warnings: list[str] = field(default_factory=list)
    _cache: dict = field(default_factory=dict, repr=False)
    paint: object = field(default=None, repr=False)  # the model's colours (paint3d.Paint), if any
    # a part that is sewn on: worked from its tip and left open where it was cut off, ``opening`` cm
    # along the surface from the tip. ``hidden``: the faces that close the cut (nobody crochets those)
    opening: float | None = None
    hidden: np.ndarray | None = field(default=None, repr=False)
    # faces that end up under a part that is sewn on: how they come out hardly matters
    covered: np.ndarray | None = field(default=None, repr=False)
    token: str = field(default_factory=lambda: uuid.uuid4().hex, repr=False)  # the same in every process
    # Simulated parent mesh in the model's frame. Used to score the seam
    # before choosing a child's pattern, including when searching in parallel.
    onto: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    def __getstate__(self):  # solver factorizations cannot be sent to other processes
        state = dict(self.__dict__)
        state["_cache"] = {}
        state["paint"] = None  # workers do not need the colours (a texture can be large)
        return state

    @property
    def shown(self) -> np.ndarray:
        """The faces that are part of the finished piece."""
        return self.F if self.hidden is None else self.F[~self.hidden]

    # ------------------------------------------------------------ basic measures
    @property
    def face_normals(self) -> np.ndarray:
        a, b, c = (self.V[self.F[:, i]] for i in range(3))
        n = np.cross(b - a, c - a)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    @property
    def face_areas(self) -> np.ndarray:
        a, b, c = (self.V[self.F[:, i]] for i in range(3))
        return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

    @property
    def area(self) -> float:
        return float(self.face_areas.sum())

    @property
    def volume(self) -> float:
        a, b, c = (self.V[self.F[:, i]] for i in range(3))
        return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)

    def mean_edge(self) -> float:
        e = self.V[self.F] - self.V[np.roll(self.F, 1, axis=1)]
        return float(np.linalg.norm(e, axis=2).mean())

    def vertex_normals(self) -> np.ndarray:
        n = np.zeros_like(self.V)
        fn = self.face_normals * self.face_areas[:, None]
        for i in range(3):
            np.add.at(n, self.F[:, i], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def principal_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """(centre, axes) with axes[0] the longest direction."""
        c = self.V.mean(axis=0)
        w, vec = np.linalg.eigh(np.cov((self.V - c).T))
        axes = vec[:, ::-1].T
        return c, axes

    def extents(self, axes: np.ndarray | None = None) -> np.ndarray:
        if axes is None:
            axes = self.principal_axes()[1]
        p = self.V @ axes.T
        return p.max(axis=0) - p.min(axis=0)

    def sample(self, n: int = 20000, seed: int = 0) -> np.ndarray:
        """Points spread evenly over the surface (area-weighted, deterministic)."""
        rng = np.random.default_rng(seed)
        a = self.face_areas
        f = rng.choice(len(self.F), size=n, p=a / a.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        A, B, C = (self.V[self.F[f, i]] for i in range(3))
        return A + u[:, None] * (B - A) + v[:, None] * (C - A)

    # ------------------------------------------------------------ operators
    def _operators(self):
        if "ops" in self._cache:
            return self._cache["ops"]
        V, F = self.V, self.F
        n = len(V)
        rows, cols, vals = [], [], []
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            u = V[F[:, j]] - V[F[:, i]]
            v = V[F[:, k]] - V[F[:, i]]
            cot = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-300)
            # the angle at vertex i weights the opposite edge (j, k)
            rows += [F[:, j], F[:, k]]
            cols += [F[:, k], F[:, j]]
            vals += [0.5 * cot, 0.5 * cot]
        W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        K = sp.diags(np.asarray(W.sum(axis=1)).ravel()) - W  # positive semi-definite stiffness
        mass = np.zeros(n)
        for i in range(3):
            np.add.at(mass, F[:, i], self.face_areas / 3.0)
        self._cache["ops"] = (K.tocsc(), mass)
        return self._cache["ops"]

    def _gradients(self, u: np.ndarray) -> np.ndarray:
        """Per-face gradient of a per-vertex function (piecewise linear)."""
        V, F = self.V, self.F
        n = self.face_normals
        A2 = 2 * self.face_areas[:, None]
        g = np.zeros((len(F), 3))
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            e = V[F[:, k]] - V[F[:, j]]  # edge opposite vertex i
            g += u[F[:, i]][:, None] * np.cross(n, e)
        return g / np.maximum(A2, 1e-300)

    def geodesic(self, sources, t_factor: float = 1.0) -> np.ndarray:
        """Geodesic distance (cm) from one or more vertices, by the heat method."""
        K, mass = self._operators()
        n = len(self.V)
        src = np.atleast_1d(sources)
        t = t_factor * self.mean_edge() ** 2
        key = ("heat", t)
        if key not in self._cache:
            self._cache[key] = factorized((sp.diags(mass) + t * K).tocsc())
        if "poisson" not in self._cache:
            reg = 1e-8 * mass.mean()
            self._cache["poisson"] = factorized((K + sp.diags(np.full(n, reg))).tocsc())
        delta = np.zeros(n)
        delta[src] = 1.0
        u = self._cache[key](delta)
        g = self._gradients(u)
        X = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)
        # integrated divergence of X at each vertex
        V, F = self.V, self.F
        div = np.zeros(n)
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            e1 = V[F[:, j]] - V[F[:, i]]
            e2 = V[F[:, k]] - V[F[:, i]]
            cross = np.maximum(np.linalg.norm(np.cross(e1, e2), axis=1), 1e-300)
            # cotangents of the angles at j and k
            a_j = V[F[:, i]] - V[F[:, j]]
            b_j = V[F[:, k]] - V[F[:, j]]
            cot_j = np.einsum("ij,ij->i", a_j, b_j) / cross
            a_k = V[F[:, i]] - V[F[:, k]]
            b_k = V[F[:, j]] - V[F[:, k]]
            cot_k = np.einsum("ij,ij->i", a_k, b_k) / cross
            val = 0.5 * (cot_k * np.einsum("ij,ij->i", e1, X) + cot_j * np.einsum("ij,ij->i", e2, X))
            np.add.at(div, F[:, i], val)
        phi = self._cache["poisson"](div)
        phi = phi - phi[src].mean()
        # the heat method's sign convention: distance grows away from the source
        if np.median(phi) < 0:
            phi = -phi
        phi = phi - phi.min()
        return phi if len(src) == 1 else self._near_line(phi, src)

    def _near_line(self, phi: np.ndarray, src: np.ndarray) -> np.ndarray:
        """The heat method is off near a line of points (a foundation chain, the edge of an opening): it
        is not 0 all along it, and everything further away is short by about as much. Within a few
        edges of the line the straight distance is right, so go by that there, and shift the rest."""
        from scipy.spatial import cKDTree

        e = cKDTree(self.V[src]).query(self.V)[0]
        a = 4.0 * self.mean_edge()
        near = phi < 2.5 * a  # (not the other side of a thin part)
        ring = near & (e > a) & (e < 2 * a)
        if not ring.any():
            return phi
        far = phi + float(np.median(e[ring] - phi[ring]))
        w = np.clip((e - a) / a, 0.0, 1.0)
        return np.where(near & (e < 2 * a), (1 - w) * e + w * far, np.maximum(far, 0.0))

    def harmonic(self, sources, sinks) -> np.ndarray:
        """The smooth function that is 0 at ``sources`` and 1 at ``sinks`` and as even as it can be
        in between (it solves Laplace's equation). Its lines run square to a tube, round a bend
        too, where distance lines from a point at one end of the tube run slanted."""
        K, _ = self._operators()
        n = len(self.V)
        fixed = np.zeros(n, dtype=bool)
        fixed[np.atleast_1d(sources)] = True
        fixed[np.atleast_1d(sinks)] = True
        val = np.zeros(n)
        val[np.atleast_1d(sinks)] = 1.0
        free = ~fixed
        u = val.copy()
        if free.any():
            K = K.tocsr()
            A = K[free][:, free].tocsc()
            u[free] = factorized(A)(-(K[free][:, fixed] @ val[fixed]))
        return np.clip(u, 0.0, 1.0)

    # ------------------------------------------------------------ distance lines
    def level_loops(self, phi: np.ndarray, level: float) -> list[np.ndarray]:
        """Closed curves where ``phi == level``, each as an (k, 3) array of points, all
        running the same way round: clockwise seen from where ``phi`` is larger, which is
        the way a right-handed crocheter works with the right side outside."""
        V, F = self.V, self.F
        # the faces sorted out once per distance field: many lines are cut from the same one
        if self._cache.get("level_phi") is not phi:
            pf = phi[F]
            self._cache["level_phi"] = phi
            self._cache["level_range"] = (pf.min(axis=1), pf.max(axis=1))
        lo, hi = self._cache["level_range"]
        near = np.nonzero((lo <= level + 1e-9) & (hi >= level - 1e-9))[0]
        pf = phi[F[near]] - level
        s = np.where(np.abs(pf) < 1e-12, 1e-12, pf) > 0
        n_up = s.sum(axis=1)
        fi = near[(n_up > 0) & (n_up < 3)]
        if len(fi) == 0:
            return []
        Fc = F[fi]
        vc = phi[Fc] - level
        vc = np.where(np.abs(vc) < 1e-12, 1e-12, vc)
        pos = vc > 0
        # the two edges of each cut face where the sign changes, in the order (0,1), (1,2), (2,0)
        ea, eb = np.array([0, 1, 2]), np.array([1, 2, 0])
        crosses = pos[:, ea] != pos[:, eb]
        ok = crosses.sum(axis=1) == 2
        Fc, vc, crosses, fi = Fc[ok], vc[ok], crosses[ok], fi[ok]
        first = np.argmax(crosses, axis=1)
        second = 2 - np.argmax(crosses[:, ::-1], axis=1)
        rows = np.arange(len(fi))
        nV = len(V)

        def edge_point(e):
            i, j = Fc[rows, ea[e]], Fc[rows, eb[e]]
            va, vb = vc[rows, ea[e]], vc[rows, eb[e]]
            t = (va / (va - vb))[:, None]
            return np.minimum(i, j) * nV + np.maximum(i, j), V[i] + t * (V[j] - V[i])

        k0, p0 = edge_point(first)
        k1, p1 = edge_point(second)
        # gradient of phi on the cut faces only, and the way round: along normal x gradient
        A0, A1, A2 = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
        fn = np.cross(A1 - A0, A2 - A0)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
        g = np.zeros((len(fi), 3))
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            g += phi[Fc[:, i]][:, None] * np.cross(fn, V[Fc[:, k]] - V[Fc[:, j]])
        fwd = np.einsum("ij,ij->i", p1 - p0, np.cross(fn, g)) >= 0
        src = np.where(fwd, k0, k1).tolist()
        dst = np.where(fwd, k1, k0).tolist()
        nxt = dict(zip(src, dst))
        point_of = dict(zip(k0.tolist(), p0))
        point_of.update(zip(k1.tolist(), p1))
        loops = []
        seen = set()
        for start in list(nxt):
            if start in seen:
                continue
            chain = [start]
            seen.add(start)
            cur = nxt.get(start)
            while cur is not None and cur != start and cur not in seen:
                chain.append(cur)
                seen.add(cur)
                cur = nxt.get(cur)
            if cur == start and len(chain) >= 3:
                loops.append(np.array([point_of[k] for k in chain]))
        return loops


def loop_length(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).sum())


def resample_loop(p: np.ndarray, n: int, start: np.ndarray | None = None) -> np.ndarray:
    """``n`` points evenly spaced along a closed loop, the first at (or nearest to) ``start``."""
    q = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    L = s[-1]
    s0 = 0.0
    if start is not None:
        s0 = project_on_loop(p, start[None])[0]
    t = (s0 + L * np.arange(n) / n) % L
    return np.column_stack([np.interp(t, s, q[:, k]) for k in range(3)])


def project_on_loop(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Arc-length position along loop ``p`` (from its first point) of the nearest point to each x."""
    q = np.vstack([p, p[:1]])
    a, b = q[:-1], q[1:]
    ab = b - a
    seg = np.linalg.norm(ab, axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    x = np.asarray(x, float)
    # every point against every piece of the loop at once
    xa = x[:, None, :] - a[None]
    t = np.clip(np.einsum("nij,ij->ni", xa, ab) / np.maximum(seg ** 2, 1e-300), 0, 1)
    off = xa - t[..., None] * ab[None]
    k = np.einsum("nij,nij->ni", off, off).argmin(axis=1)
    return s[k] + t[np.arange(len(x)), k] * seg[k]


# ------------------------------------------------------------------ loading

def load_surface(path: str | Path, *, height_cm: float | None = None, width_cm: float | None = None,
                 detail_cm: float = 0.25) -> tuple[Surface, tuple[np.ndarray, float]]:
    """Load, clean and scale a mesh. Returns the surface (cm) and the (centre, scale) that
    map the file's coordinates to it: ``(p - centre) * scale``. An open or tangled mesh is
    repaired (see ``repair3d``); refuses with a reason when it cannot be made one closed surface.

    ``height_cm`` is the model's longest dimension, ``width_cm`` the largest across it.
    ``detail_cm``: triangles are split until no edge is longer than this.
    """
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("could not read a triangle mesh from the file")
    warnings: list[str] = []
    from .paint3d import read_paint

    paint = read_paint(mesh)
    mesh, notes = closed_mesh(mesh)
    warnings += notes
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:
        mesh.invert()
    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=np.int64)
    surf = Surface(V, F)
    ext = surf.extents()
    if height_cm:
        scale = height_cm / ext[0]
    elif width_cm:
        scale = width_cm / ext[1]
    else:
        scale = 1.0
        warnings.append("no size given: mesh units were taken as cm")
    centre = V.mean(axis=0)
    V = (V - centre) * scale
    # split long edges so distance lines follow the surface closely
    for _ in range(8):
        e = np.linalg.norm(V[F] - V[np.roll(F, 1, axis=1)], axis=2)
        if e.max() <= detail_cm:
            break
        V, F = trimesh.remesh.subdivide_to_size(V, F, max_edge=detail_cm, max_iter=20)
        V = np.asarray(V)
        F = np.asarray(F)
    if len(F) > 400_000:
        warnings.append("very detailed mesh: this will be slow")
    if paint is not None:
        paint.V = (paint.V - centre) * scale
    return Surface(V, F, warnings, paint=paint), (centre, scale)


def closed_mesh(mesh):
    """Clean a trimesh and make it one closed surface. Returns (mesh, warnings).

    Exact repeats, flat triangles and loose vertices are removed, cracks are welded, only
    the largest part is kept, and holes or tangles are repaired (``repair3d``); raises
    ValueError when no closed shape can be made."""
    from .repair3d import make_closed, weld_cracks

    warnings: list[str] = []
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight:
        mesh, _ = weld_cracks(mesh)
    parts = mesh.split(only_watertight=False)
    joined = 0
    if len(parts) > 1:
        areas = np.array([p.area for p in parts])
        order = np.argsort(-areas)
        main = parts[order[0]]
        # parts that touch or push into the main one (a head on a body, an ear in a head)
        # belong to the shape: they are joined into one surface. Small bits are ignored.
        ref = Surface(np.asarray(main.vertices, float), np.asarray(main.faces))
        gap = 0.01 * float(np.linalg.norm(main.extents))
        touching = [parts[i] for i in order[1:] if areas[i] > 0.02 * areas.max()
                    and closest_points(np.asarray(parts[i].vertices, float), ref, k=6)[0].min() < gap]
        others = [i for i in order[1:] if areas[i] > 0.02 * areas.max()]
        if touching:
            import trimesh

            mesh = trimesh.util.concatenate([main] + touching)
            joined = len(touching)
        else:
            mesh = main
        if len(others) > joined:
            warnings.append(f"the file has {len(others) + 1 - joined} separate parts that do not touch: "
                            "only the largest was used")
    mesh, rep = make_closed(mesh, rebuild=joined > 0)
    if joined:
        warnings.append(f"{joined + 1} overlapping parts of the model were joined into one shape")
    warnings += rep.messages()
    return mesh, warnings


def close_holes(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Close each hole (a loop of edges used by only one triangle) with a smooth patch facing
    the same way as the surface around it. Returns (V, F, holes closed)."""
    from .repair3d import fill_holes

    V2, F2, patches = fill_holes(np.asarray(V, float), np.asarray(F, np.int64))
    return V2, F2, len(patches)


def _point_triangle(p, a, b, c):
    """Closest points on triangles (a, b, c) to points p, all (n, 3) (Ericson's method)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - b
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - c
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = np.where(np.abs(va + vb + vc) < 1e-300, 1e-300, va + vb + vc)
    v = vb / denom
    w = vc / denom
    out = a + ab * v[:, None] + ac * w[:, None]  # inside the face
    sel = lambda m: m[:, None]
    # edges
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    t = np.where(m, (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-300), 0)
    out = np.where(sel(m), b + t[:, None] * (c - b), out)
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = np.where(m, d2 / np.maximum(d2 - d6, 1e-300), 0)
    out = np.where(sel(m), a + t[:, None] * ac, out)
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = np.where(m, d1 / np.maximum(d1 - d3, 1e-300), 0)
    out = np.where(sel(m), a + t[:, None] * ab, out)
    # corners
    out = np.where(sel((d6 >= 0) & (d5 <= d6)), c, out)
    out = np.where(sel((d3 >= 0) & (d4 <= d3)), b, out)
    out = np.where(sel((d1 <= 0) & (d2 <= 0)), a, out)
    return out


def closest_points(points: np.ndarray, surf: "Surface", k: int = 12, tree=None,
                   return_face: bool = False):
    """(distance, closest point) on the surface for each point, and with ``return_face`` the
    triangle it lies on."""
    cent = surf.V[surf.F].mean(axis=1)
    tree = tree or cKDTree(cent)
    k = min(k, len(surf.F))
    _, cand = tree.query(points, k=k)
    cand = cand.reshape(len(points), -1)
    best = np.full(len(points), np.inf)
    where = np.zeros_like(points)
    face = np.zeros(len(points), dtype=np.int64)
    for j in range(cand.shape[1]):
        f = surf.F[cand[:, j]]
        q = _point_triangle(points, surf.V[f[:, 0]], surf.V[f[:, 1]], surf.V[f[:, 2]])
        d = np.linalg.norm(points - q, axis=1)
        better = d < best
        best[better] = d[better]
        where[better] = q[better]
        face[better] = cand[better, j]
    if return_face:
        return best, where, face
    return best, where


def surface_distance(points: np.ndarray, surf: "Surface", k: int = 12, tree=None) -> np.ndarray:
    """Distance from each point to the surface (to the closest point on any triangle)."""
    return closest_points(points, surf, k, tree)[0]


def nearest_vertex(surf: Surface, point) -> int:
    return int(cKDTree(surf.V).query(np.asarray(point, float))[1])
