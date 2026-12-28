"""High-fidelity model: passive filling of an idealised left ventricle (3D solid, FEniCSx 0.7).

Geometry: thick-walled ellipsoid truncated at the base. Material: Guccione transversely
isotropic hyperelasticity with fibres rotating linearly through the wall, nearly
incompressible (Taylor-Hood P2/P1 displacement/pressure). Loads: follower pressure on the
endocardium; the base is clamped. Units: mm, kPa. Values are illustrative and are not
fitted to patient data. Requires the environment in `../navier_stokes/environment.yml`.

Fibres and stiffness are evaluated at quadrature points, not per element: a cell-wise
constant fibre misses the rotation through the wall whenever only one element spans it,
which biased displacements by up to 1.6 mm in testing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import basix
import basix.ufl
import numpy as np
import ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from numpy.typing import NDArray
from petsc4py import PETSc

FloatArray = NDArray[np.float64]
CACHE_DIR = Path(__file__).parent / ".cache"

R_ENDO, L_ENDO, WALL, Z_BASE = 25.0, 60.0, 10.0, 15.0  # semi-axes, wall thickness, base height
B_T, B_FS = 2.0, 4.0  # Guccione cross-fibre and shear exponents
BULK = 1.0e3
PRESSURES = (0.5, 1.0, 1.5)
QUAD_DEGREE = 4


@dataclass(frozen=True)
class Tissue:
    """The uncertain inputs, in physical units."""

    stiffness: float  # Guccione C of healthy tissue [kPa]
    scar_factor: float  # C multiplier at the scar centre
    scar_angle: float  # circumferential position [rad]
    scar_height: float  # 0 = apex, 1 = base
    scar_radius: float  # [mm]; Gaussian std is 0.6 * radius
    fibre_endo: float = 60.0  # [deg]
    fibre_epi: float = -60.0  # [deg]
    b_f: float = 8.0  # Guccione fibre exponent


def wall_point(phi: FloatArray, height: FloatArray, depth: FloatArray) -> FloatArray:
    """Reference position from angle, height (0 apex, 1 base) and depth (0 endo, 1 epi)."""
    r_ax, l_ax = R_ENDO + WALL * depth, L_ENDO + WALL * depth
    z = -l_ax + height * (Z_BASE + l_ax)
    r = r_ax * np.sqrt(np.maximum(0.0, 1.0 - (z / l_ax) ** 2))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)


def wall_depth(x: FloatArray) -> FloatArray:
    """Depth coordinate of points `x` (n, 3), by bisection on the ellipsoid family."""
    lo, hi = np.full(len(x), -0.6), np.full(len(x), 1.6)
    r2 = x[:, 0] ** 2 + x[:, 1] ** 2
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        outside = r2 / (R_ENDO + WALL * mid) ** 2 + (x[:, 2] / (L_ENDO + WALL * mid)) ** 2 > 1
        lo, hi = np.where(outside, mid, lo), np.where(outside, hi, mid)
    return 0.5 * (lo + hi)


def to_midwall(x: FloatArray) -> FloatArray:
    d = wall_depth(x)
    r = (R_ENDO + WALL / 2) / (R_ENDO + WALL * d)
    return np.c_[x[:, :2] * r[:, None], x[:, 2] * (L_ENDO + WALL / 2) / (L_ENDO + WALL * d)]


def stiffness_field(tissue: Tissue, midwall: FloatArray) -> FloatArray:
    centre = wall_point(np.array(tissue.scar_angle), np.array(tissue.scar_height), np.array(0.5))
    d2 = ((midwall - centre) ** 2).sum(axis=1)
    bump = np.exp(-d2 / (2 * (0.6 * tissue.scar_radius) ** 2))
    return np.asarray(tissue.stiffness * np.exp(np.log(tissue.scar_factor) * bump))


def _tet_mesh(h: float) -> tuple[FloatArray, NDArray[np.int64]]:
    path = CACHE_DIR / f"mesh_{h:g}.npz"
    if path.exists():
        d = np.load(path)
        return d["x"], d["cells"]
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    solids = []
    for r, length in ((R_ENDO + WALL, L_ENDO + WALL), (R_ENDO, L_ENDO)):
        tag = occ.addSphere(0, 0, 0, 1)
        occ.dilate([(3, tag)], 0, 0, 0, r, r, length)
        solids.append((3, tag))
    shell, _ = occ.cut([solids[0]], [solids[1]])
    occ.cut(shell, [(3, occ.addBox(-99, -99, Z_BASE, 198, 198, 198))])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.6 * h)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    _, _, conn = gmsh.model.mesh.getElements(3)
    gmsh.finalize()
    used, cells = np.unique(conn[0], return_inverse=True)
    index = {int(t): i for i, t in enumerate(tags)}
    x = xyz.reshape(-1, 3)[[index[int(t)] for t in used]]
    cells = cells.reshape(-1, 4).astype(np.int64)
    CACHE_DIR.mkdir(exist_ok=True)
    new = path.with_name(f"{path.stem}_{os.getpid()}.npz")  # several jobs may build it at once
    np.savez(new, x=x, cells=cells)
    os.replace(new, path)
    return x, cells


class LeftVentricle:
    """Reusable solver: forms and factorisation workspace are built once per mesh size."""

    def __init__(self, h: float = 9.0) -> None:
        x, cells = _tet_mesh(h)
        coord = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
        self.mesh = m = mesh.create_mesh(MPI.COMM_SELF, cells, x, ufl.Mesh(coord))
        m.topology.create_connectivity(2, 3)
        facets = mesh.exterior_facet_indices(m.topology)
        mids = mesh.compute_midpoints(m, 2, facets)
        on_base = mids[:, 2] > Z_BASE - 1e-6
        endo = np.sort(facets[~on_base & (wall_depth(mids) < 0.5)])
        tags = mesh.meshtags(m, 2, endo, np.ones(len(endo), np.int32))
        ds = ufl.Measure("ds", m, subdomain_data=tags, metadata={"quadrature_degree": QUAD_DEGREE})(1)

        p2 = basix.ufl.element("Lagrange", "tetrahedron", 2, shape=(3,))
        p1 = basix.ufl.element("Lagrange", "tetrahedron", 1)
        self.V = V = fem.functionspace(m, basix.ufl.mixed_element([p2, p1]))
        self.w = fem.Function(V)
        u, p = ufl.split(self.w)
        v, _ = ufl.TestFunctions(V)
        Vu, _ = V.sub(0).collapse()
        dofs = fem.locate_dofs_topological((V.sub(0), Vu), 2, facets[on_base])
        self.bc = fem.dirichletbc(fem.Function(Vu), dofs, V.sub(0))

        # Quadrature-point geometry: everything the material fields need, precomputed.
        n_cells = m.topology.index_map(3).size_local
        all_cells = np.arange(n_cells, dtype=np.int32)
        qp, _ = basix.make_quadrature(basix.CellType.tetrahedron, QUAD_DEGREE)
        Q0 = fem.functionspace(m, basix.ufl.quadrature_element("tetrahedron", (), "default", QUAD_DEGREE))
        xq = np.asarray(fem.Expression(ufl.SpatialCoordinate(m), qp).eval(m, all_cells)).reshape(-1, 3)
        self._qdofs = np.array([Q0.dofmap.cell_dofs(i) for i in all_cells]).ravel()
        self._midwall = to_midwall(xq)
        self._depth, normal, self._circ, self._long = self.wall_axes(xq)
        self._f = [fem.Function(Q0) for _ in range(3)]
        n_fun = [fem.Function(Q0) for _ in range(3)]
        for k in range(3):
            n_fun[k].x.array[self._qdofs] = normal[:, k]
        f0, n0 = ufl.as_vector(self._f), ufl.as_vector(n_fun)
        s0 = ufl.cross(n0, f0)

        self._C = fem.Function(Q0)
        self._b_f = fem.Constant(m, 8.0)
        self._pressure = fem.Constant(m, 0.0)
        eye = ufl.Identity(3)
        F = eye + ufl.grad(u)
        J = ufl.det(F)
        E = (F.T * F - eye) / 2

        def strain(a: ufl.core.expr.Expr, b: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
            return ufl.inner(a, E * b)

        exponent = (
            self._b_f * strain(f0, f0) ** 2
            + B_T * (strain(s0, s0) ** 2 + strain(n0, n0) ** 2 + 2 * strain(s0, n0) ** 2)
            + 2 * B_FS * (strain(f0, s0) ** 2 + strain(f0, n0) ** 2)
        )
        energy = self._C / 2 * (ufl.exp(exponent) - 1) + p * (J - 1) - p**2 / (2 * BULK)
        dx = ufl.Measure("dx", m, metadata={"quadrature_degree": QUAD_DEGREE, "quadrature_rule": "default"})
        cofactor_n = J * ufl.inv(F).T * ufl.FacetNormal(m)
        res_vol = ufl.derivative(energy * dx, self.w, ufl.TestFunction(V))
        res_surf = self._pressure * ufl.inner(cofactor_n, v) * ds
        rel = ufl.SpatialCoordinate(m) + u - ufl.as_vector((0, 0, Z_BASE))

        # Volume and surface terms stay in separate forms/matrices: ffcx 0.7 cannot compile
        # quadrature-element coefficients together with a facet integral.
        CACHE_DIR.mkdir(exist_ok=True)
        jit = {"cffi_extra_compile_args": ["-O2"], "cache_dir": str(CACHE_DIR / "jit")}
        self._res = [fem.form(r, jit_options=jit) for r in (res_vol, res_surf)]
        self._jac = [fem.form(ufl.derivative(r, self.w), jit_options=jit) for r in (res_vol, res_surf)]
        self._volume = fem.form(-ufl.inner(rel, cofactor_n) / 3 * ds, jit_options=jit)
        self._A = [fem_petsc.create_matrix(j) for j in self._jac]
        self._b = fem_petsc.create_vector(self._res[0])
        self._dw = self._b.duplicate()
        self._ksp = PETSc.KSP().create(m.comm)
        self._ksp.setType("preonly")
        self._ksp.getPC().setType("lu")
        self._ksp.getPC().setFactorSolverType("mumps")
        self._ksp.setOperators(self._A[0])

        phi, hgt, dep = np.meshgrid(np.arange(8) * np.pi / 4, (0.15, 0.4, 0.6, 0.8), (0.25, 0.75), indexing="ij")
        self.sensors = wall_point(phi.ravel(), hgt.ravel(), dep.ravel())
        hits = geometry.compute_colliding_cells(
            m, geometry.compute_collisions_points(geometry.bb_tree(m, 3), self.sensors), self.sensors
        )
        self._sensor_cells = np.array([hits.links(i)[0] for i in range(len(self.sensors))], np.int32)
        self.volumes: list[float] = []

    @staticmethod
    def wall_axes(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Depth and local (normal, circumferential, longitudinal) unit vectors at `x`."""
        d = np.clip(wall_depth(x), 0.0, 1.0)
        normal = np.c_[x[:, :2] / (R_ENDO + WALL * d)[:, None] ** 2, x[:, 2] / (L_ENDO + WALL * d) ** 2]
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        circ = np.c_[-x[:, 1], x[:, 0], np.zeros(len(x))]
        circ /= np.linalg.norm(circ, axis=1)[:, None]
        return d, normal, circ, np.cross(normal, circ)

    def _set_tissue(self, t: Tissue) -> None:
        angle = np.deg2rad(t.fibre_endo + (t.fibre_epi - t.fibre_endo) * self._depth)[:, None]
        fibre = np.cos(angle) * self._circ + np.sin(angle) * self._long
        for k in range(3):
            self._f[k].x.array[self._qdofs] = fibre[:, k]
        self._C.x.array[self._qdofs] = stiffness_field(t, self._midwall)
        self._b_f.value = t.b_f

    def _newton(self) -> bool:
        r0 = 1.0
        for it in range(14):
            with self._b.localForm() as local:
                local.set(0.0)
            for r in self._res:
                fem_petsc.assemble_vector(self._b, r)
            fem_petsc.set_bc(self._b, [self.bc], self.w.vector, -1.0)
            norm = self._b.norm()
            if it == 0:
                r0 = max(1.0, norm)
            if not np.isfinite(norm) or norm > 1e6:
                return False
            if norm < 1e-7 * r0:
                return True
            for A, j, diag in zip(self._A, self._jac, (1.0, 0.0), strict=True):
                A.zeroEntries()
                fem_petsc.assemble_matrix(A, j, bcs=[self.bc], diagonal=diag)
                A.assemble()
            self._A[0].axpy(1.0, self._A[1], PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
            self._ksp.solve(self._b, self._dw)
            self.w.x.array[:] -= self._dw.array
        return False

    def solve(self, tissue: Tissue, pressures: tuple[float, ...] = PRESSURES) -> FloatArray:
        """Sensor displacements, shape (n_pressures, n_sensors, 3), by adaptive load stepping."""
        self._set_tissue(tissue)
        self.w.x.array[:] = 0.0
        self.volumes = []
        current, step, out = 0.0, 0.25, []
        for target in pressures:
            while current < target - 1e-9:
                previous = self.w.x.array.copy()
                dp = min(step, target - current)
                self._pressure.value = current + dp
                if self._newton():
                    current += dp
                    step = min(1.6 * step, 0.5)
                else:
                    self.w.x.array[:] = previous
                    step = dp / 2
                    if step < 0.01:
                        raise RuntimeError(f"Ventricle solve did not converge for {tissue}.")
            self.volumes.append(float(fem.assemble_scalar(self._volume)) / 1e3)
            out.append(self.w.sub(0).eval(self.sensors, self._sensor_cells))
        return np.array(out)
