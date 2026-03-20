"""
morphis.quantum — Quantum circuit visualization toolkit.

Provides reusable building blocks for visualizing quantum circuits
and algorithms using the morphis geometric algebra framework.

Modules:
    geometry       — Shared mesh primitives (spheres, edges, trails, discs,
                     heightfields, ribbons, bar charts)
    circuit        — Gate matrices, trajectory interpolation, plane fitting
    embeddings     — Geometric embeddings (Bloch, hypercube, cube, toroid,
                     interference, Hopf fibration)
    choreography   — Animation sequencer (fade-in, gate sequences, sweeps)
"""

from morphis.quantum.choreography import Choreography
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
    bloch_angles,
    concurrence,
    create_torus_knot,
    create_torus_surface,
    cube_edges,
    cube_vertices,
    entanglement_s,
    grover_amplitudes,
    grover_amplitudes_mid_oracle,
    hopf_fiber,
    hopf_fiber_from_bloch,
    hopf_fibers_along_path,
    hopf_map,
    hypercube_edges,
    hypercube_vertices_3d,
    interference_heights,
    interference_heights_timed,
    interference_sources,
    linear_entropy,
    state_to_cube,
    state_to_toroid,
    stereographic_s3,
    toroid_params_str,
)
from morphis.quantum.geometry import (
    create_bar_chart_3d,
    create_disc_mesh,
    create_edge_mesh,
    create_heightfield,
    create_ribbon,
    create_sphere,
    create_trail_mesh,
    update_heightfield,
    update_sphere,
)


__all__ = [
    # choreography
    "Choreography",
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
    # embeddings — bloch/cube/hypercube/toroid
    "bloch_angles",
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
    # embeddings — hopf fibration
    "hopf_fiber",
    "hopf_fiber_from_bloch",
    "hopf_fibers_along_path",
    "hopf_map",
    "stereographic_s3",
    # embeddings — interference
    "interference_heights",
    "interference_heights_timed",
    "interference_sources",
    # geometry
    "create_bar_chart_3d",
    "create_disc_mesh",
    "create_edge_mesh",
    "create_heightfield",
    "create_ribbon",
    "create_sphere",
    "create_trail_mesh",
    "update_heightfield",
    "update_sphere",
]
