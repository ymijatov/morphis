"""
3-Qubit Entanglement — Cube Visualization

Visualizes entanglement geometrically for a 3-qubit system.
A cube (3D hypercube) has 8 basis states |000>...|111> at its corners.

3D Embedding for |psi>:
  X = <Z1> · S  (qubit 0 bias)
  Y = <Z2> · S  (qubit 1 bias)
  Z = <Z3> · S  (qubit 2 bias)

Key insight: separable states live on the cube surface.
Entangled states are pulled toward the interior.
GHZ = (|000> + |111>)/sqrt(2) maps to the cube center (0,0,0).

Two modes:
  --amp   Amplitude cube (default): vertex sphere radius = amplitude
  --dive  State point trajectory: single point dives into cube interior

GHZ round trip: |000> -> H(q0) -> CNOT(q0,q1) -> CNOT(q1,q2) -> GHZ -> reverse

Run:
  uv run python -m morphis.examples.quantum.entanglement_cube
  uv run python -m morphis.examples.quantum.entanglement_cube --dive
"""

import argparse

from numpy import (
    abs as np_abs,
    array,
    kron,
    sqrt,
    zeros,
)

from morphis.quantum import (
    I2,
    P0,
    P1,
    H,
    X,
    compute_trajectory,
    compute_trajectory_with_metric,
    create_disc_mesh,
    create_edge_mesh,
    create_sphere,
    create_trail_mesh,
    cube_edges,
    cube_vertices,
    fit_gate_plane,
    linear_entropy,
    state_to_cube,
    update_sphere,
)
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60
SCALE = 0.6

# Timing
DURATION_FADE_IN = 2.0
DURATION_GATE = 2.5
PAUSE_GATE = 1.0
HOLD_FINAL = 4.0

# Colors — amp mode
COLOR_VERTEX_AMP = (0.2, 0.6, 0.9)  # Vertex spheres — blue
COLOR_VERTEX_DIVE = (0.45, 0.45, 0.5)  # Vertex spheres — grey (dive mode)
COLOR_STATE = (0.25, 0.65, 0.95)  # State point — blue
COLOR_EDGES = (0.55, 0.55, 0.6)  # Cube edges — medium grey
COLOR_DISC_LOCAL = (0.3, 0.75, 0.35)  # Local gate disc — green
COLOR_DISC_ENTANGLING = (0.85, 0.25, 0.2)  # Entangling gate disc — red
COLOR_TRAIL = (0.5, 0.55, 0.65)  # Trail — blue-grey
COLOR_LABEL = (0.75, 0.75, 0.8)  # Vertex labels — light grey

# Sphere sizing (amp mode)
RADIUS_BASE = 0.02
RADIUS_SCALE = 0.18


# =============================================================================
# Quantum Simulation — Composite Gates
# =============================================================================

# 8x8 composite gates for 3 qubits
H3 = kron(kron(H, I2), I2)  # H on qubit 0
CNOT01 = kron(kron(P0, I2), I2) + kron(kron(P1, X), I2)  # CNOT q0→q1
CNOT12 = kron(I2, kron(P0, I2)) + kron(I2, kron(P1, X))  # CNOT q1→q2


# =============================================================================
# Embedding wrappers (bind scale parameter)
# =============================================================================


def _embed(state):
    return state_to_cube(state, scale=SCALE)


# =============================================================================
# Cube Geometry
# =============================================================================

VERTEX_POSITIONS, VERTEX_LABELS = cube_vertices(scale=SCALE)
CUBE_EDGES = cube_edges()
LABEL_OFFSET = 0.1


def add_vertex_labels(scene):
    """Add state labels to each cube vertex via the backend."""
    for pos, label in zip(VERTEX_POSITIONS, VERTEX_LABELS, strict=False):
        ox = LABEL_OFFSET if pos[0] >= 0 else -LABEL_OFFSET
        oy = LABEL_OFFSET if pos[1] >= 0 else -LABEL_OFFSET
        oz = LABEL_OFFSET if pos[2] >= 0 else -LABEL_OFFSET
        label_pos = array([pos[0] + ox, pos[1] + oy, pos[2] + oz])
        scene._backend.add_text(label, label_pos, color=COLOR_LABEL, font_size=12)


# =============================================================================
# Scene — Amplitude Cube (--amp)
# =============================================================================


def create_amp_scene():
    """
    Visualize GHZ round trip with vertex sphere radius = amplitude.

    |000> -> H(q0) -> CNOT(q0,q1) -> CNOT(q1,q2) -> GHZ -> reverse
    """
    state_000 = zeros(8, dtype=complex)
    state_000[0] = 1.0

    gates = [
        ("H(q0)", H3, False),
        ("CNOT(q0,q1)", CNOT01, True),
        ("CNOT(q1,q2)", CNOT12, True),
        ("CNOT(q1,q2)", CNOT12, True),
        ("CNOT(q0,q1)", CNOT01, True),
        ("H(q0)", H3, False),
    ]

    # Compute states and trajectories
    states = [state_000]
    trajectories = []
    plane_infos = []

    for _name, gate, is_ent in gates:
        traj = compute_trajectory(states[-1], gate, _embed)
        trajectories.append(traj)
        center, normal, _ = fit_gate_plane(traj)
        plane_infos.append((center, normal, is_ent))
        states.append(gate @ states[-1])

    # Console output
    print()
    print("3-Qubit Entanglement — Cube Visualization (amplitude)")
    print("=" * 54)
    print()
    print("  Embedding: <Z1>, <Z2>, <Z3> -> cube corners")
    print("  Vertex radius = amplitude of basis state")
    print("  GHZ = two opposite corners (|000> and |111>)")
    print()

    labels = [
        "|000> -> superposition",
        "spreading entanglement",
        "-> GHZ (two corners)",
        "GHZ -> partial",
        "disentangling",
        "-> |000> (one corner)",
    ]
    for i, (name, _, _) in enumerate(gates):
        amps = np_abs(states[i + 1])
        max_amp = max(amps)
        print(f"  {name:16s} {labels[i]:28s} max|a| = {max_amp:.3f}")
    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    vertex_spheres = []
    for idx in range(8):
        amp = abs(state_000[idx])
        radius = RADIUS_BASE + amp * RADIUS_SCALE
        s = create_sphere(VERTEX_POSITIONS[idx], radius, n_phi=8, n_theta=6)
        vertex_spheres.append(s)

    edge_mesh = create_edge_mesh(VERTEX_POSITIONS, CUBE_EDGES)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=LARGE_SQUARE,
        show_basis=False,
    )

    scene.add(edge_mesh, color=COLOR_EDGES, opacity=0.5)

    for s in vertex_spheres:
        scene.add(s, color=COLOR_VERTEX_AMP, opacity=0.85)

    scene.add_light(position=(4, -3, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(2.8, 2.2, 2.8),
        focal_point=(0, 0, 0),
    )

    add_vertex_labels(scene)

    # =========================================================================
    # Animation
    # =========================================================================

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in
    uniform_amp = 1.0 / sqrt(8)
    n_fade = int(DURATION_FADE_IN * FRAME_RATE)
    for frame in range(n_fade):
        progress = ease_in_out_cubic((frame + 1) / n_fade)
        for idx in range(8):
            target_amp = abs(state_000[idx])
            amp = uniform_amp + progress * (target_amp - uniform_amp)
            radius = RADIUS_BASE + amp * RADIUS_SCALE
            update_sphere(vertex_spheres[idx], VERTEX_POSITIONS[idx], radius, n_phi=8, n_theta=6)
        scene.capture(t)
        t += dt

    # Animate each gate
    for gate_idx, (_name, _gate, is_ent) in enumerate(gates):
        traj = trajectories[gate_idx]
        center, normal, _ = plane_infos[gate_idx]

        disc_color = COLOR_DISC_ENTANGLING if is_ent else COLOR_DISC_LOCAL
        disc = create_disc_mesh(center, normal, radius=0.6)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        state_before = states[gate_idx]
        state_after = states[gate_idx + 1]

        n_frames = int(DURATION_GATE * FRAME_RATE)
        for frame in range(n_frames):
            progress = ease_in_out_cubic((frame + 1) / n_frames)

            for idx in range(8):
                amp_from = abs(state_before[idx])
                amp_to = abs(state_after[idx])
                amp = amp_from + progress * (amp_to - amp_from)
                radius = RADIUS_BASE + amp * RADIUS_SCALE
                update_sphere(vertex_spheres[idx], VERTEX_POSITIONS[idx], radius, n_phi=8, n_theta=6)

            scene.capture(t)
            t += dt

        for _ in range(int(PAUSE_GATE * FRAME_RATE)):
            scene.capture(t)
            t += dt

        scene.remove(disc_id)

    # Hold final
    for _ in range(int(HOLD_FINAL * FRAME_RATE)):
        scene.capture(t)
        t += dt

    return scene


# =============================================================================
# Scene — State Point Dive (--dive)
# =============================================================================


def create_dive_scene():
    """
    Visualize GHZ round trip as a state point moving through the cube interior.

    The cube surface represents separable states.
    The point dives into the cube's heart as entanglement builds.
    """
    state_000 = zeros(8, dtype=complex)
    state_000[0] = 1.0

    gates = [
        ("H(q0)", H3, False),
        ("CNOT(q0,q1)", CNOT01, True),
        ("CNOT(q1,q2)", CNOT12, True),
        ("CNOT(q1,q2)", CNOT12, True),
        ("CNOT(q0,q1)", CNOT01, True),
        ("H(q0)", H3, False),
    ]

    # Compute states, trajectories, and entropies
    states = [state_000]
    trajectories = []
    entropy_traces = []
    plane_infos = []

    for _name, gate, is_ent in gates:
        traj, entropies = compute_trajectory_with_metric(states[-1], gate, _embed, linear_entropy)
        trajectories.append(traj)
        entropy_traces.append(entropies)
        center, normal, _ = fit_gate_plane(traj)
        plane_infos.append((center, normal, is_ent))
        states.append(gate @ states[-1])

    # Console output
    print()
    print("3-Qubit Entanglement — Cube Visualization (dive)")
    print("=" * 50)
    print()
    print("  Embedding: <Z1>, <Z2>, <Z3> -> cube corners")
    print("  Separable states on cube surface, entangled -> interior")
    print("  GHZ state = cube center")
    print()

    descriptions = [
        "corner -> face  ",
        "face -> edge    ",
        "edge -> center  ",
        "center -> edge  ",
        "edge -> face    ",
        "face -> corner  ",
    ]
    suffixes = ["", "", "   <- GHZ", "", "", ""]
    for i, (name, _, _) in enumerate(gates):
        sl_start = entropy_traces[i][0]
        sl_end = entropy_traces[i][-1]
        print(f"  {name:16s} {descriptions[i]} S_L = {sl_start:.2f} -> {sl_end:.2f}{suffixes[i]}")
    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    vertex_spheres = []
    for pos in VERTEX_POSITIONS:
        s = create_sphere(pos, 0.03, n_phi=8, n_theta=6)
        vertex_spheres.append(s)

    edge_mesh = create_edge_mesh(VERTEX_POSITIONS, CUBE_EDGES)

    start_pos = _embed(state_000)
    state_sphere = create_sphere(tuple(start_pos), 0.06)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=LARGE_SQUARE,
        show_basis=False,
    )

    scene.add(edge_mesh, color=COLOR_EDGES, opacity=0.5)

    for s in vertex_spheres:
        scene.add(s, color=COLOR_VERTEX_DIVE, opacity=0.5)

    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    scene.add_light(position=(4, -3, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(2.8, 2.2, 2.8),
        focal_point=(0, 0, 0),
    )

    add_vertex_labels(scene)

    # =========================================================================
    # Animation
    # =========================================================================

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in
    for _ in range(int(DURATION_FADE_IN * FRAME_RATE)):
        scene.capture(t)
        t += dt

    # Animate each gate
    for gate_idx, (_name, _gate, is_ent) in enumerate(gates):
        traj = trajectories[gate_idx]
        center, normal, _ = plane_infos[gate_idx]

        disc_color = COLOR_DISC_ENTANGLING if is_ent else COLOR_DISC_LOCAL
        disc = create_disc_mesh(center, normal, radius=0.6)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        trail = create_trail_mesh(traj)
        trail_id = scene.add(trail, color=COLOR_TRAIL, opacity=0.4)

        n_frames = int(DURATION_GATE * FRAME_RATE)
        for frame in range(n_frames):
            progress = ease_in_out_cubic((frame + 1) / n_frames)

            traj_idx = int(progress * (len(traj) - 1))
            traj_idx = min(traj_idx, len(traj) - 1)
            pos = traj[traj_idx]

            update_sphere(state_sphere, tuple(pos), 0.06)
            scene.capture(t)
            t += dt

        for _ in range(int(PAUSE_GATE * FRAME_RATE)):
            scene.capture(t)
            t += dt

        scene.remove(disc_id)
        scene.remove(trail_id)

    # Hold final
    for _ in range(int(HOLD_FINAL * FRAME_RATE)):
        scene.capture(t)
        t += dt

    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the 3-qubit entanglement cube visualization."""
    parser = argparse.ArgumentParser(
        description="3-Qubit Entanglement — Cube Visualization",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--amp",
        action="store_true",
        default=True,
        help="Amplitude cube (default)",
    )
    group.add_argument(
        "--dive",
        action="store_true",
        help="State point trajectory through cube interior",
    )
    args = parser.parse_args()

    if args.dive:
        scene = create_dive_scene()
    else:
        scene = create_amp_scene()

    print()
    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
