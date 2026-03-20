"""
2-Qubit Entanglement — Toroidal Visualization

Implements the geometric state-space model from:

    Bley, Neilson & Castaneda, "The Two-Qubit Singlet/Triplet: Toroidal
    State Spaces and Geometry," arXiv:2212.03448 (2022).
    https://arxiv.org/abs/2212.03448

Two-qubit states map to an annular toroid where:
    θ₁  →  angle around tube cross-section  (qubit 1 Bloch circle)
    θ₂  →  angle around torus major axis    (qubit 2 Bloch circle)
    s   →  radial depth in annular volume   (entanglement: s = αδ − βγ)

Key identity: r² + |s|² = (½)²  links purity (r) and entanglement (|s|).

Three concentric torus shells:
    Outer surface (s = +½):  maximally entangled states (torus knots)
    Separable shell (s = 0): product states
    Inner surface (s = −½):  maximally entangled states (torus knots)

Two modes:
  --bell   Bell round trip (default): |00⟩ → H⊗I → CNOT → Bell → reverse
  --sweep  Continuous CRy sweep: traces arc from separable shell to outer surface

Run:
  uv run python -m morphis.examples.quantum.entanglement_toroid
  uv run python -m morphis.examples.quantum.entanglement_toroid --sweep
"""

import argparse

from numpy import (
    array,
    cos,
    eye,
    kron,
    linspace,
    pi,
    sin,
    sqrt,
)

from morphis.quantum import (
    I2,
    H,
    compute_trajectory,
    concurrence,
    create_disc_mesh,
    create_sphere,
    create_torus_knot,
    create_torus_surface,
    create_trail_mesh,
    fit_gate_plane,
    state_to_toroid,
    toroid_params_str,
    update_sphere,
)
from morphis.quantum.embeddings import (
    R_TUBE_INNER,
    R_TUBE_OUTER,
    R_TUBE_SEP,
    entanglement_s,
)
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60

# Timing — Bell mode
DURATION_FADE_IN = 2.0
DURATION_GATE = 2.5
PAUSE_GATE = 1.0
HOLD_FINAL = 4.0

# Timing — Sweep mode
SWEEP_DURATION = 10.0

# Colors
COLOR_STATE = (0.95, 0.85, 0.2)  # State sphere — bright gold
COLOR_OUTER = (0.3, 0.55, 0.85)  # Outer surface — cool blue
COLOR_INNER = (0.85, 0.4, 0.3)  # Inner surface — warm red
COLOR_SEPARABLE = (0.3, 0.7, 0.4)  # Separable shell — green
COLOR_KNOT = (0.85, 0.3, 0.6)  # Torus knot — magenta
COLOR_TRAIL = (0.7, 0.65, 0.3)  # Trail — muted gold
COLOR_DISC_LOCAL = (0.3, 0.75, 0.35)  # Local gate disc — green
COLOR_DISC_ENTANGLING = (0.85, 0.25, 0.2)  # Entangling gate disc — red


# =============================================================================
# Quantum Gates
# =============================================================================

HI = kron(H, I2)  # H on qubit 1, I on qubit 2

CNOT = array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ],
    dtype=complex,
)


def cry_gate(theta):
    """Controlled-Ry gate: qubit 1 controls Ry(theta) on qubit 2."""
    gate = eye(4, dtype=complex)
    gate[2, 2] = cos(theta / 2)
    gate[2, 3] = -sin(theta / 2)
    gate[3, 2] = sin(theta / 2)
    gate[3, 3] = cos(theta / 2)
    return gate


# =============================================================================
# Scene — Bell Round Trip
# =============================================================================


def create_bell_scene():
    """
    Visualize the Bell round trip on the toroid.

    |00⟩ → H⊗I → |+0⟩ → CNOT → |Φ+⟩ (Bell) → CNOT → |+0⟩ → H⊗I → |00⟩

    Ref: Bley, Neilson & Castaneda (arXiv:2212.03448)

    Phase 1 (H⊗I): statepoint moves along separable shell (s stays 0).
    Phase 2 (CNOT): statepoint lifts off the separable shell, spiraling
        outward through the annular volume to the outer surface (s → +½).
    Phases 3-4: reverse journey back to |00⟩.
    """
    state_00 = array([1, 0, 0, 0], dtype=complex)

    gates = [
        ("H⊗I", HI, False),
        ("CNOT", CNOT, True),
        ("CNOT", CNOT, True),
        ("H⊗I", HI, False),
    ]

    # Compute states and trajectories
    states = [state_00]
    trajectories = []
    plane_infos = []

    for _name, gate, is_ent in gates:
        traj = compute_trajectory(states[-1], gate, state_to_toroid)
        trajectories.append(traj)
        center, normal, _ = fit_gate_plane(traj)
        plane_infos.append((center, normal, is_ent))
        states.append(gate @ states[-1])

    # Console output
    print()
    print("2-Qubit Entanglement — Toroidal Visualization")
    print("=" * 50)
    print()
    print("  Toroidal embedding (Bley, Neilson & Castaneda 2022):")
    print("    θ₁: qubit 1 angle → around tube cross-section")
    print("    θ₂: qubit 2 angle → around torus major axis")
    print("    s = αδ − βγ       → radial depth (entanglement)")
    print()
    print("  Outer surface (blue):   maximally entangled, s = +½")
    print("  Separable shell (green): product states, s = 0")
    print("  Inner surface (red):    maximally entangled, s = −½")
    print()

    labels = ["|00⟩ → |+0⟩", "|+0⟩ → |Φ+⟩", "|Φ+⟩ → |+0⟩", "|+0⟩ → |00⟩"]
    descs = [
        "local (separable shell)",
        "entangling! (→ outer surface)",
        "disentangling (→ shell)",
        "local (separable shell)",
    ]
    for i, (name, _, _) in enumerate(gates):
        c_val = concurrence(states[i + 1])
        params = toroid_params_str(states[i + 1])
        print(f"  {name}:  {labels[i]:16s} {descs[i]:32s}")
        print(f"          {params}  C = {c_val:.2f}")

    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    outer_torus = create_torus_surface(R_TUBE_OUTER)
    inner_torus = create_torus_surface(R_TUBE_INNER)
    separable_torus = create_torus_surface(R_TUBE_SEP)

    knot_points = create_torus_knot(s_value=+0.5)
    knot_trail = create_trail_mesh(knot_points, width=0.012)

    start_pos = state_to_toroid(state_00)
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

    scene.add(outer_torus, color=COLOR_OUTER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(inner_torus, color=COLOR_INNER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(separable_torus, color=COLOR_SEPARABLE, opacity=0.12, smooth_shading=True, show_edges=False)

    scene.add(knot_trail, color=COLOR_KNOT, opacity=0.5)
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    scene.add_light(position=(5, -5, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 3, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(4.5, -3.0, 3.5),
        focal_point=(0, 0, 0),
    )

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
        disc = create_disc_mesh(center, normal, radius=0.5)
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

    # Hold final state
    for _ in range(int(HOLD_FINAL * FRAME_RATE)):
        scene.capture(t)
        t += dt

    return scene


# =============================================================================
# Scene — Continuous CRy Sweep
# =============================================================================


def create_sweep_scene():
    """
    Visualize continuous CRy sweep on the toroid.

    Starting from |+0⟩ = (|00⟩ + |10⟩)/√2 (on separable shell),
    CRy(θ) for θ: 0 → 2π sweeps the state from the separable shell
    through the annular volume to the outer surface and back.

    Concurrence = |sin(θ/2)|, peaking at θ = π (Bell state, s = +½).

    Ref: Bley, Neilson & Castaneda (arXiv:2212.03448)
    """
    state_plus0 = array([1, 0, 1, 0], dtype=complex) / sqrt(2)

    # Console output
    print()
    print("2-Qubit Entanglement — Toroidal CRy Sweep")
    print("=" * 48)
    print()
    print("  Toroidal embedding (Bley, Neilson & Castaneda 2022):")
    print("    θ₁: qubit 1 angle → around tube cross-section")
    print("    θ₂: qubit 2 angle → around torus major axis")
    print("    s = αδ − βγ       → radial depth (entanglement)")
    print()
    print("  Starting from |+0⟩ (on separable shell)")
    print("  Applying CRy(θ) for θ: 0 → 2π")
    print("  Concurrence = |sin(θ/2)|, peak at θ=π (Bell state)")
    print()

    # Precompute full sweep trajectory
    n_sweep = 256
    thetas = linspace(0, 2 * pi, n_sweep)
    sweep_states = []
    sweep_positions = []

    for theta in thetas:
        gate = cry_gate(theta)
        s = gate @ state_plus0
        sweep_states.append(s)
        sweep_positions.append(state_to_toroid(s))

    sweep_positions = array(sweep_positions)

    # Report key points
    for theta_val, label in [
        (0, "start"),
        (pi / 2, "quarter"),
        (pi, "peak"),
        (3 * pi / 2, "three-quarter"),
        (2 * pi, "end"),
    ]:
        idx = int(theta_val / (2 * pi) * (n_sweep - 1))
        s_val = entanglement_s(sweep_states[idx])
        c_val = concurrence(sweep_states[idx])
        print(f"  θ = {theta_val / pi:.1f}π ({label:14s}): s = {s_val:+.3f}, C = {c_val:.2f}")
    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    outer_torus = create_torus_surface(R_TUBE_OUTER)
    inner_torus = create_torus_surface(R_TUBE_INNER)
    separable_torus = create_torus_surface(R_TUBE_SEP)

    knot_points = create_torus_knot(s_value=+0.5)
    knot_trail = create_trail_mesh(knot_points, width=0.012)

    sweep_trail = create_trail_mesh(sweep_positions, width=0.006)

    start_pos = sweep_positions[0]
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

    scene.add(outer_torus, color=COLOR_OUTER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(inner_torus, color=COLOR_INNER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(separable_torus, color=COLOR_SEPARABLE, opacity=0.12, smooth_shading=True, show_edges=False)

    scene.add(knot_trail, color=COLOR_KNOT, opacity=0.5)
    scene.add(sweep_trail, color=COLOR_TRAIL, opacity=0.25)

    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    scene.add_light(position=(5, -5, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 3, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(4.5, -3.0, 3.5),
        focal_point=(0, 0, 0),
    )

    # =========================================================================
    # Animation
    # =========================================================================

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in
    for _ in range(int(DURATION_FADE_IN * FRAME_RATE)):
        scene.capture(t)
        t += dt

    # Sweep animation
    n_frames = int(SWEEP_DURATION * FRAME_RATE)
    for frame in range(n_frames):
        progress = ease_in_out_cubic((frame + 1) / n_frames)
        idx = int(progress * (n_sweep - 1))
        idx = min(idx, n_sweep - 1)

        pos = sweep_positions[idx]
        update_sphere(state_sphere, tuple(pos), 0.06)

        scene.capture(t)
        t += dt

    # Hold final
    for _ in range(int(HOLD_FINAL * FRAME_RATE)):
        scene.capture(t)
        t += dt

    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the toroidal two-qubit entanglement visualization."""
    parser = argparse.ArgumentParser(
        description="2-Qubit Entanglement — Toroidal Visualization",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--bell",
        action="store_true",
        default=True,
        help="Bell round trip (default)",
    )
    group.add_argument(
        "--sweep",
        action="store_true",
        help="Continuous CRy sweep",
    )
    args = parser.parse_args()

    if args.sweep:
        scene = create_sweep_scene()
    else:
        scene = create_bell_scene()

    print()
    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
