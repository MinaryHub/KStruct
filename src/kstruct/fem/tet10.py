"""Quadratic tetrahedron (TET10) and quadratic triangle (TRI6) element math, vectorized
over all elements with NumPy.

Natural coordinates (r, s, t); barycentric L0 = 1-r-s-t, L1 = r, L2 = s, L3 = t.
Voigt order for stress/strain: xx, yy, zz, xy, yz, zx (engineering shear strains).
"""

from __future__ import annotations

import numpy as np

EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

# 4-point Gauss rule, exact for quadratic integrands; weights sum to tet volume 1/6
_A, _B = 0.5854101966249685, 0.1381966011250105
GAUSS_POINTS = np.array([[_B, _B, _B], [_A, _B, _B], [_B, _A, _B], [_B, _B, _A]])
GAUSS_WEIGHTS = np.full(4, 1.0 / 24.0)

# natural coordinates of the 10 nodes
NODE_POINTS = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    + [
        [0.5 * (a + b) for a, b in zip(p, q, strict=True)]
        for p, q in (
            ([0, 0, 0], [1, 0, 0]),
            ([0, 0, 0], [0, 1, 0]),
            ([0, 0, 0], [0, 0, 1]),
            ([1, 0, 0], [0, 1, 0]),
            ([1, 0, 0], [0, 0, 1]),
            ([0, 1, 0], [0, 0, 1]),
        )
    ],
    dtype=float,
)

# linear extrapolation from the 4 Gauss points to the 4 corners: L(corner) = M · values
_TO_CORNERS = np.linalg.inv(
    np.column_stack([1.0 - GAUSS_POINTS.sum(axis=1), GAUSS_POINTS])  # (gauss, L0..L3)
)


def to_nodes(values: np.ndarray) -> np.ndarray:
    """(E, 10, k) element nodal values from Gauss point values (E, 4, k): the linear field
    through the four points (for strains of a straight-edged element, exactly the field
    inside it). Evaluating the gradients at the nodes themselves instead fails on
    strongly curved elements, whose mapping all but collapses at a corner: a pin bonded
    to a plate showed 1350 MPa where 111 were."""
    corners = np.einsum("cg,egk->eck", _TO_CORNERS, values)
    a, b = zip(*EDGES, strict=True)
    return np.concatenate([corners, 0.5 * (corners[:, list(a)] + corners[:, list(b)])], axis=1)


# d L_i / d(r, s, t)
_DL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)


def _barycentric(p: np.ndarray) -> np.ndarray:
    r, s, t = p
    return np.array([1 - r - s - t, r, s, t])


def shape_functions(p: np.ndarray) -> np.ndarray:
    L = _barycentric(p)
    corner = L * (2 * L - 1)
    edge = [4 * L[i] * L[j] for i, j in EDGES]
    return np.concatenate([corner, edge])


def shape_derivatives(p: np.ndarray) -> np.ndarray:
    """dN/d(r,s,t), shape (10, 3)."""
    L = _barycentric(p)
    dN = np.zeros((10, 3))
    for i in range(4):
        dN[i] = (4 * L[i] - 1) * _DL[i]
    for k, (i, j) in enumerate(EDGES):
        dN[4 + k] = 4 * (L[i] * _DL[j] + L[j] * _DL[i])
    return dN


def elasticity_matrix(E: float, nu: float) -> np.ndarray:
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] = lam + 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def gradients(X: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Physical shape-function gradients at natural point p.

    X: (E, 10, 3) element node coordinates.
    Returns dN/dx (E, 10, 3) and |det J| (E,).
    """
    dN = shape_derivatives(p)
    J = np.einsum("eni,nj->eij", X, dN)  # J[e, i, j] = d x_i / d r_j
    det = np.linalg.det(J)
    if np.any(np.abs(det) < 1e-14 * np.abs(det).max()):
        raise ValueError("degenerate element in mesh")
    invJ = np.linalg.inv(J)
    dNdx = np.einsum("nj,eji->eni", dN, invJ)
    return dNdx, np.abs(det)


def strain_matrix(dNdx: np.ndarray) -> np.ndarray:
    """B matrices (E, 6, 30) mapping element displacements [u0x u0y u0z u1x ...] to strain."""
    n_el = dNdx.shape[0]
    B = np.zeros((n_el, 6, 30))
    dx, dy, dz = dNdx[..., 0], dNdx[..., 1], dNdx[..., 2]
    B[:, 0, 0::3] = dx
    B[:, 1, 1::3] = dy
    B[:, 2, 2::3] = dz
    B[:, 3, 0::3] = dy
    B[:, 3, 1::3] = dx
    B[:, 4, 1::3] = dz
    B[:, 4, 2::3] = dy
    B[:, 5, 0::3] = dz
    B[:, 5, 2::3] = dx
    return B


def stiffness(X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Element stiffness matrices (E, 30, 30) for per-element D (E, 6, 6)."""
    K = np.zeros((X.shape[0], 30, 30))
    for p, w in zip(GAUSS_POINTS, GAUSS_WEIGHTS, strict=True):
        dNdx, det = gradients(X, p)
        B = strain_matrix(dNdx)
        # batched matmul (BLAS) is several times faster than the equivalent einsum
        K += (B.transpose(0, 2, 1) @ (D @ B)) * (det * w)[:, None, None]
    return K


def isotropic_blocks(grads: np.ndarray, dv: np.ndarray, E: np.ndarray, nu: np.ndarray):
    """Σ_g Bᵀ D B dv for an isotropic elastic material, as node blocks (E, 10, 10, 3, 3).

    grads: (g, E, 10, 3) shape-function gradients, dv: (g, E) volume weights. With
    H_ai,bj = Σ_g ∂ᵢN_a ∂ⱼN_b dv the block is λ H_ab + μ H_abᵀ + μ tr(H_ab) I: one product
    of (30, g) matrices instead of g products with the 6×6 elasticity matrix.
    """
    n_el, n_g = grads.shape[1], grads.shape[0]
    A = np.moveaxis(grads, 0, -1).reshape(n_el, 30, n_g)
    H = (A * dv.T[:, None, :]) @ A.transpose(0, 2, 1)
    H = H.reshape(n_el, 10, 3, 10, 3).transpose(0, 1, 3, 2, 4)
    lam = (E * nu / ((1 + nu) * (1 - 2 * nu)))[:, None, None, None, None]
    mu = (E / (2 * (1 + nu)))[:, None, None, None, None]
    K = lam * H + mu * H.transpose(0, 1, 2, 4, 3)
    trace = mu[..., 0, 0] * (H[..., 0, 0] + H[..., 1, 1] + H[..., 2, 2])
    for i in range(3):
        K[..., i, i] += trace
    return K


def stiffness_blocks(X: np.ndarray, E: np.ndarray, nu: np.ndarray) -> np.ndarray:
    """Element stiffness as node blocks (E, 10, 10, 3, 3) for per-element E and ν."""
    points = [gradients(X, p) for p in GAUSS_POINTS]
    grads = np.stack([g for g, _ in points])
    dv = np.stack([det * w for (_, det), w in zip(points, GAUSS_WEIGHTS, strict=True)])
    return isotropic_blocks(grads, dv, E, nu)


def mass_lumped_volume(X: np.ndarray) -> np.ndarray:
    """Consistent nodal volume weights (E, 10): integral of N_i over each element."""
    out = np.zeros((X.shape[0], 10))
    for p, w in zip(GAUSS_POINTS, GAUSS_WEIGHTS, strict=True):
        _, det = gradients(X, p)
        out += np.outer(det * w, shape_functions(p))
    return out


def mass_diagonal(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(diagonal of ∫N_a N_b dV (E, 10), element volumes (E,)); Keast rule."""
    dets = np.stack(
        [gradients(X, p)[1] * w for p, w in zip(_KEAST_POINTS, _KEAST_WEIGHTS, strict=True)],
        axis=1,
    )
    N = np.array([shape_functions(p) for p in _KEAST_POINTS])
    return dets @ N**2, dets.sum(axis=1)


def nodal_mass(X: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Consistent mass ∫ρ N_a N_b (E, 10, 10) for per-element density rho (E,); the same for
    x, y and z.

    N_a N_b is degree 4, so this uses the 11-point Keast rule.
    """
    dets = np.stack(
        [gradients(X, p)[1] * w for p, w in zip(_KEAST_POINTS, _KEAST_WEIGHTS, strict=True)]
    )
    N = np.array([shape_functions(p) for p in _KEAST_POINTS])
    products = np.einsum("ga,gb->gab", N, N).reshape(len(N), 100)
    return ((dets * rho).T @ products).reshape(-1, 10, 10)


# Keast 11-point rule (degree 4) for the reference tetrahedron, weights sum to 1/6
_K1, _K2, _K3 = 0.0714285714285714, 0.785714285714286, 0.399403576166799
_K4 = 0.100596423833201
_KEAST_POINTS = np.array(
    [
        [0.25, 0.25, 0.25],
        [_K1, _K1, _K1],
        [_K2, _K1, _K1],
        [_K1, _K2, _K1],
        [_K1, _K1, _K2],
        [_K3, _K3, _K4],
        [_K3, _K4, _K3],
        [_K4, _K3, _K3],
        [_K4, _K4, _K3],
        [_K4, _K3, _K4],
        [_K3, _K4, _K4],
    ]
)
_KEAST_WEIGHTS = np.array(
    [-0.0131555555555556] + [0.00762222222222222] * 4 + [0.0248888888888889] * 6
)


# 6-point degree-4 rule on the unit triangle (barycentric), weights sum to 1
_A6, _WA6 = 0.445948490915965, 0.223381589678011
_B6, _WB6 = 0.091576213509771, 0.109951743655322
TRI_POINTS = np.array(
    [
        [_A6, _A6, 1 - 2 * _A6],
        [_A6, 1 - 2 * _A6, _A6],
        [1 - 2 * _A6, _A6, _A6],
        [_B6, _B6, 1 - 2 * _B6],
        [_B6, 1 - 2 * _B6, _B6],
        [1 - 2 * _B6, _B6, _B6],
    ]
)
TRI_WEIGHTS = np.array([_WA6] * 3 + [_WB6] * 3)


def tri6_shape(l0, l1, l2) -> np.ndarray:
    """TRI6 shape functions (..., 6) at barycentric points; the midsides are opposite the
    corners: (1,2) (0,2) (0,1)."""
    return np.stack(
        [
            l0 * (2 * l0 - 1),
            l1 * (2 * l1 - 1),
            l2 * (2 * l2 - 1),
            4 * l1 * l2,
            4 * l0 * l2,
            4 * l0 * l1,
        ],
        axis=-1,
    )


def tri6_derivatives(l0, l1, l2) -> tuple[np.ndarray, np.ndarray]:
    """∂N/∂l1 and ∂N/∂l2 (..., 6) with l0 = 1 - l1 - l2."""
    zero = np.zeros_like(l0)
    d1 = np.stack([1 - 4 * l0, 4 * l1 - 1, zero, 4 * l2, -4 * l2, 4 * (l0 - l1)], axis=-1)
    d2 = np.stack([1 - 4 * l0, zero, 4 * l2 - 1, 4 * l1, 4 * (l0 - l2), -4 * l1], axis=-1)
    return d1, d2


def tri6_area_vectors(X: np.ndarray) -> np.ndarray:
    """(S, 6, 3) ∂x/∂l1 × ∂x/∂l2 / 2 at TRI_POINTS: length = area density of the curved
    face (its weighted sum is the area), direction = outward normal."""
    d1, d2 = tri6_derivatives(*TRI_POINTS.T)  # (6 points, 6 nodes)
    return 0.5 * np.cross(d1 @ X, d2 @ X)


def _without_dust(weights: np.ndarray, area: np.ndarray) -> np.ndarray:
    # the corner weights of a flat face are exactly zero; keep them so
    scale = area.reshape(-1, *[1] * (weights.ndim - 1))
    return np.where(np.abs(weights) < 1e-12 * scale, 0.0, weights)


def tri6_load_weights(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For boundary TRI6 faces (S, 6, 3): nodal weights ∫N dA of a uniform traction, the
    unit normal of the corner triangle (pointing out of the solid), and the area. Both
    integrals follow the curved face: over the corner triangles a coarse cylinder has
    several per cent too little area to cool by.

    For a flat TRI6, a uniform traction q gives nodal forces 0 at corners and q*A/3 at
    midside nodes.
    """
    cross = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    normal = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    density = np.linalg.norm(tri6_area_vectors(X), axis=2) * TRI_WEIGHTS  # (S, points)
    area = density.sum(axis=1)
    weights = density @ tri6_shape(*TRI_POINTS.T)
    return _without_dust(weights, area), normal, area


def tri6_pressure_weights(X: np.ndarray) -> np.ndarray:
    """(S, 6, 3) ∫N n dA with the outward normal n of the curved face: the nodal forces of
    a unit traction along the normal (exact: the integrand is a degree-4 polynomial)."""
    vectors = tri6_area_vectors(X)
    N = tri6_shape(*TRI_POINTS.T)
    weights = np.einsum("p,pa,spk->sak", TRI_WEIGHTS, N, vectors)
    return _without_dust(weights, np.linalg.norm(vectors, axis=2) @ TRI_WEIGHTS)
