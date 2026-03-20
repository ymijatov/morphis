"""
morphis.quantum — Quantum circuit visualization toolkit.

Provides reusable building blocks for visualizing quantum circuits
and algorithms using the morphis geometric algebra framework.

Modules:
    geometry    — Shared mesh primitives (spheres, edges, trails, discs)
    circuit     — Gate matrices, trajectory interpolation, plane fitting
    embeddings  — Geometric embeddings (Bloch, hypercube, cube, toroid)
"""

from morphis.quantum.circuit import (
    I2,
    P0,
    P1,
    H,
    X,
    Z,
    compute_trajectory,
    compute_trajectory_with_metric,
    controlled,
    fit_gate_plane,
    tensor,
)
from morphis.quantum.embeddings import (
    concurrence,
    create_torus_knot,
    create_torus_surface,
    cube_edges,
    cube_vertices,
    entanglement_s,
    grover_amplitudes,
    grover_amplitudes_mid_oracle,
    hypercube_edges,
    hypercube_vertices_3d,
    linear_entropy,
    state_to_cube,
    state_to_toroid,
    toroid_params_str,
)
from morphis.quantum.geometry import (
    create_disc_mesh,
    create_edge_mesh,
    create_sphere,
    create_trail_mesh,
    update_sphere,
)


__all__ = [
    # circuit
    "H",
    "I2",
    "P0",
    "P1",
    "X",
    "Z",
    "compute_trajectory",
    "compute_trajectory_with_metric",
    "controlled",
    "fit_gate_plane",
    "tensor",
    # embeddings
    "concurrence",
    "create_torus_knot",
    "create_torus_surface",
    "cube_edges",
    "cube_vertices",
    "entanglement_s",
    "grover_amplitudes",
    "grover_amplitudes_mid_oracle",
    "hypercube_edges",
    "hypercube_vertices_3d",
    "linear_entropy",
    "state_to_cube",
    "state_to_toroid",
    "toroid_params_str",
    # geometry
    "create_disc_mesh",
    "create_edge_mesh",
    "create_sphere",
    "create_trail_mesh",
    "update_sphere",
]
