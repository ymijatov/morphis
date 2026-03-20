"""
Quantum Phase Estimation — Cube Visualization

Visualizes QPE with 3 counting qubits + 1 eigenstate qubit on a 3D cube.
Only the 8 active states (eigenstate=|1>) are shown, mapped to cube vertices.

Counting register state k (0-7) in binary q0q1q2 maps to cube vertex at
((-1)^q0, (-1)^q1, (-1)^q2) * SCALE.

Visual encoding:
  Sphere radius  = amplitude |a_k|
  Sphere color   = complex phase angle (HSV hue wheel)
  Centroid sphere = probability-weighted average position (blue)
  Gate discs      = green (local) / red (entangling)

Two phase examples:
  --exact  phi=1/4 — amplitude concentrates cleanly on |010>|1> (default)
  --leaky  phi=1/3 — spectral leakage across several states
  --both   run both examples sequentially

Animation modes:
  default   gate-by-gate
  --phase   phase-by-phase (faster)

Run:
  uv run python -m morphis.examples.quantum.qpe_cube
  uv run python -m morphis.examples.quantum.qpe_cube --leaky
  uv run python -m morphis.examples.quantum.qpe_cube --phase
"""

import argparse
import colorsys

from numpy import (
    abs as np_abs,
    angle,
    array,
    exp,
    pi,
    sin,
    sqrt,
    zeros,
)

from morphis.quantum import (
    H,
    create_disc_mesh,
    create_edge_mesh,
    create_sphere,
    create_trail_mesh,
    update_sphere,
)
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60
N_QUBITS = 4
N_STATES = 16
SCALE = 0.6

# Timing
DURATION_FADE_IN = 1.0
DURATION_GATE = 0.8
DURATION_CU_PULSE = 0.8
DURATION_PHASE = 3.0
PAUSE_BETWEEN = 0.3
HOLD_FINAL = 3.0

# Colors
COLOR_EDGES = (0.55, 0.55, 0.6)  # Cube edges — medium grey
COLOR_LABEL = (0.75, 0.75, 0.8)  # Vertex labels — light grey
COLOR_CENTROID = (0.25, 0.65, 0.95)  # Centroid point — blue
COLOR_DISC_LOCAL = (0.3, 0.75, 0.35)  # Local gate disc — green
COLOR_DISC_ENTANGLING = (0.85, 0.25, 0.2)  # Entangling gate disc — red
COLOR_TRAIL = (0.5, 0.55, 0.65)  # Centroid trail — blue-grey
COLOR_DEAD_PHASE = (0.4, 0.4, 0.45)  # Zero-amplitude vertices — grey

# Sphere sizing
RADIUS_BASE = 0.02
RADIUS_SCALE = 0.18
BREATH_FACTOR = 0.05


# =============================================================================
# Quantum Simulation
# =============================================================================


def apply_single_qubit_gate(state, gate, target, n_qubits):
    """Apply a 2x2 gate to one qubit in the state vector."""
    new_state = zeros(2**n_qubits, dtype=complex)
    for i in range(2**n_qubits):
        bit = (i >> (n_qubits - 1 - target)) & 1
        j = i ^ (1 << (n_qubits - 1 - target))
        if bit == 0:
            new_state[i] += gate[0, 0] * state[i] + gate[0, 1] * state[j]
        else:
            new_state[i] += gate[1, 0] * state[j] + gate[1, 1] * state[i]
    return new_state


def apply_controlled_phase(state, control, target, phase, n_qubits):
    """Apply controlled-U where U = diag(1, e^{i*phase})."""
    new_state = state.copy()
    for i in range(2**n_qubits):
        ctrl_bit = (i >> (n_qubits - 1 - control)) & 1
        tgt_bit = (i >> (n_qubits - 1 - target)) & 1
        if ctrl_bit == 1 and tgt_bit == 1:
            new_state[i] = state[i] * exp(1j * phase)
    return new_state


def apply_swap(state, q1, q2, n_qubits):
    """Swap two qubits."""
    new_state = state.copy()
    for i in range(2**n_qubits):
        b1 = (i >> (n_qubits - 1 - q1)) & 1
        b2 = (i >> (n_qubits - 1 - q2)) & 1
        if b1 != b2 and i < (i ^ (1 << (n_qubits - 1 - q1)) ^ (1 << (n_qubits - 1 - q2))):
            j = i ^ (1 << (n_qubits - 1 - q1)) ^ (1 << (n_qubits - 1 - q2))
            new_state[j] = state[i]
            new_state[i] = state[j]
    return new_state


def simulate_qpe(phi):
    """
    Run QPE circuit and return snapshots after each gate.

    Returns list of (label, state_vector, affected_indices) tuples.
    """
    snapshots = []
    state = zeros(N_STATES, dtype=complex)
    state[1] = 1.0  # |0001> — eigenstate qubit = |1>
    snapshots.append(("Initial |0001>", state.copy(), set()))

    # Phase 1: Hadamard layer
    for q in range(3):
        state = apply_single_qubit_gate(state, H, q, N_QUBITS)
        label = f"H on q{q}"
        if q == 2:
            label += " — 8 states in superposition"
        snapshots.append((label, state.copy(), None))

    # Phase 2: Controlled-U kicks
    powers = [4, 2, 1]
    for q, power in zip(range(3), powers, strict=False):
        phase = power * 2 * pi * phi
        affected = set()
        for i in range(N_STATES):
            ctrl_bit = (i >> (N_QUBITS - 1 - q)) & 1
            tgt_bit = (i >> (N_QUBITS - 1 - 3)) & 1
            if ctrl_bit == 1 and tgt_bit == 1:
                affected.add(i)
        state = apply_controlled_phase(state, q, 3, phase, N_QUBITS)
        snapshots.append((
            f"CU^{power} (q{q} ctrl) — phase kick {power}·2πφ",
            state.copy(),
            affected,
        ))

    # Phase 3: Inverse QFT on q0,q1,q2
    state = apply_swap(state, 0, 2, N_QUBITS)
    snapshots.append(("SWAP q0↔q2", state.copy(), None))

    state = apply_single_qubit_gate(state, H, 2, N_QUBITS)
    snapshots.append(("IQFT: H on q2", state.copy(), None))

    phase_r2 = -pi / 2
    affected = set()
    for i in range(N_STATES):
        if (i >> (N_QUBITS - 1 - 1)) & 1 and (i >> (N_QUBITS - 1 - 2)) & 1:
            affected.add(i)
    for i in affected:
        state[i] *= exp(1j * phase_r2)
    snapshots.append(("IQFT: CR2† (q1,q2)", state.copy(), affected))

    state = apply_single_qubit_gate(state, H, 1, N_QUBITS)
    snapshots.append(("IQFT: H on q1", state.copy(), None))

    phase_r3 = -pi / 4
    affected = set()
    for i in range(N_STATES):
        if (i >> (N_QUBITS - 1 - 0)) & 1 and (i >> (N_QUBITS - 1 - 2)) & 1:
            affected.add(i)
    for i in affected:
        state[i] *= exp(1j * phase_r3)
    snapshots.append(("IQFT: CR3† (q0,q2)", state.copy(), affected))

    affected = set()
    for i in range(N_STATES):
        if (i >> (N_QUBITS - 1 - 0)) & 1 and (i >> (N_QUBITS - 1 - 1)) & 1:
            affected.add(i)
    for i in affected:
        state[i] *= exp(1j * phase_r2)
    snapshots.append(("IQFT: CR2† (q0,q1)", state.copy(), affected))

    state = apply_single_qubit_gate(state, H, 0, N_QUBITS)
    snapshots.append(("IQFT: H on q0", state.copy(), None))

    return snapshots


# =============================================================================
# Cube Geometry
# =============================================================================


def cube_vertices_3d():
    """Map 8 counting register states to cube vertices."""
    positions = []
    for k in range(8):
        q0 = (k >> 2) & 1
        q1 = (k >> 1) & 1
        q2 = k & 1
        x = (-1) ** q0 * SCALE
        y = (-1) ** q1 * SCALE
        z = (-1) ** q2 * SCALE
        positions.append((x, y, z))
    return positions


def cube_edges_list():
    """Generate 12 edges of the cube (vertices differing by 1 bit)."""
    edges = []
    for i in range(8):
        for bit in range(3):
            j = i ^ (1 << bit)
            if i < j:
                edges.append((i, j))
    return edges


LABEL_OFFSET = 0.1


def add_vertex_labels(scene, positions):
    """Add state labels to each cube vertex via the backend."""
    for k in range(8):
        bits = format(k, "03b")
        label = f"|{bits}>"
        pos = positions[k]
        ox = LABEL_OFFSET if pos[0] >= 0 else -LABEL_OFFSET
        oy = LABEL_OFFSET if pos[1] >= 0 else -LABEL_OFFSET
        oz = LABEL_OFFSET if pos[2] >= 0 else -LABEL_OFFSET
        label_pos = array([pos[0] + ox, pos[1] + oy, pos[2] + oz])
        scene._backend.add_text(label, label_pos, color=COLOR_LABEL, font_size=12)


# =============================================================================
# Animation Helpers
# =============================================================================


def amp_to_radius(amplitude):
    """Convert complex amplitude to sphere radius."""
    return RADIUS_BASE + abs(amplitude) * RADIUS_SCALE


def breathing_pulse(progress):
    """Breathing pulse: expand then contract over [0, 1]."""
    return 1.0 + BREATH_FACTOR * sin(pi * progress)


def phase_to_color(amplitude):
    """Convert complex amplitude to RGB tuple via HSV phase mapping."""
    if abs(amplitude) < 1e-6:
        return COLOR_DEAD_PHASE
    theta = angle(amplitude)
    h = (theta + pi) / (2 * pi)
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.95)
    return (r, g, b)


def compute_centroid(state, positions, active_indices):
    """Probability-weighted average of vertex positions."""
    total = 0.0
    cx, cy, cz = 0.0, 0.0, 0.0
    for k in range(8):
        p = abs(state[active_indices[k]]) ** 2
        total += p
        cx += p * positions[k][0]
        cy += p * positions[k][1]
        cz += p * positions[k][2]
    if total < 1e-12:
        return array([0.0, 0.0, 0.0])
    return array([cx / total, cy / total, cz / total])


def set_sphere_color(scene, element_id, color):
    """Update the color of a sphere via direct VTK actor access."""
    tracked = scene._elements.get(element_id)
    if tracked is None:
        return
    bid = tracked.backend_ids[0]
    actor = scene._backend.get_actor(bid)
    if actor is not None:
        actor.GetProperty().SetColor(*color)


def classify_gate(label):
    """Classify gate as local/entangling and determine disc normal."""
    if "H on q0" in label:
        return False, array([1.0, 0.0, 0.0])
    elif "H on q1" in label:
        return False, array([0.0, 1.0, 0.0])
    elif "H on q2" in label:
        return False, array([0.0, 0.0, 1.0])
    else:
        return True, array([1.0, 1.0, 1.0]) / sqrt(3)


# =============================================================================
# Phase Legend
# =============================================================================


def add_phase_legend(scene):
    """Build a phase-angle color legend from small spheres + text labels."""
    legend_angles = [-pi, -pi / 2, 0, pi / 2, pi]
    legend_labels = ["-π", "-π/2", "0", "π/2", "π"]
    x = -1.2
    y = 0.0
    z_positions = [-0.4, -0.2, 0.0, 0.2, 0.4]

    scene._backend.add_text(
        "Phase",
        array([x, y, z_positions[-1] + 0.12]),
        color=COLOR_LABEL,
        font_size=11,
    )

    for theta, lbl, z in zip(legend_angles, legend_labels, z_positions, strict=False):
        amp = exp(1j * theta)
        color = phase_to_color(amp)
        s = create_sphere((x, y, z), 0.025)
        scene.add(s, color=color, opacity=0.9)
        scene._backend.add_text(
            lbl,
            array([x + 0.07, y, z]),
            color=COLOR_LABEL,
            font_size=10,
        )


# =============================================================================
# Scene Construction
# =============================================================================


def create_scene(phi, mode="gate"):
    """
    Build and animate the QPE cube visualization.

    Args:
        phi: Phase to estimate (e.g. 0.25 or 1/3)
        mode: "gate" for gate-by-gate, "phase" for phase-by-phase
    """
    estimated = round(phi * 8) % 8
    est_bits = format(estimated, "03b")

    print(f"QPE — Cube Visualization (phi = {phi:.4f})")
    print("=" * 50)
    print(f"Qubits:          {N_QUBITS} (3 counting + 1 eigenstate)")
    print("Active states:   8 (counting register mapped to cube)")
    print(f"Phase:           phi = {phi:.4f}")
    print(f"Expected answer: |{est_bits}>|1> (vertex {estimated})")
    print()

    # Run simulation
    snapshots = simulate_qpe(phi)

    active_indices = [2 * k + 1 for k in range(8)]

    # =========================================================================
    # Geometry
    # =========================================================================

    positions = cube_vertices_3d()
    edges = cube_edges_list()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    initial_state = snapshots[0][1]
    spheres = []
    for k in range(8):
        radius = amp_to_radius(initial_state[active_indices[k]])
        s = create_sphere(positions[k], radius)
        spheres.append(s)

    edge_mesh = create_edge_mesh(positions, edges)

    centroid_pos = compute_centroid(initial_state, positions, active_indices)
    centroid_sphere = create_sphere(tuple(centroid_pos), 0.05)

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

    sphere_ids = []
    for k, s in enumerate(spheres):
        initial_color = phase_to_color(initial_state[active_indices[k]])
        eid = scene.add(s, color=initial_color, opacity=0.85)
        sphere_ids.append(eid)

    scene.add(centroid_sphere, color=COLOR_CENTROID, opacity=0.8)

    scene.add_light(position=(5, -3, 5), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(2.8, 2.2, 2.8),
        focal_point=(0, 0, 0),
    )

    add_vertex_labels(scene, positions)
    add_phase_legend(scene)

    # =========================================================================
    # Animation
    # =========================================================================

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in
    for _ in range(int(DURATION_FADE_IN * FRAME_RATE) + 1):
        scene.capture(t)
        t += dt

    # Hold initial
    for _ in range(int(0.3 * FRAME_RATE)):
        scene.capture(t)
        t += dt

    if mode == "gate":
        t = _animate_gate_by_gate(
            scene,
            spheres,
            sphere_ids,
            centroid_sphere,
            positions,
            snapshots,
            active_indices,
            t,
            dt,
        )
    else:
        t = _animate_phase_by_phase(
            scene,
            spheres,
            sphere_ids,
            centroid_sphere,
            positions,
            snapshots,
            active_indices,
            t,
            dt,
        )

    # Report final probabilities
    final_state = snapshots[-1][1]
    probs = np_abs(final_state) ** 2
    print()
    print("  Final probabilities (active states):")
    for k in range(8):
        idx = active_indices[k]
        if probs[idx] > 0.005:
            bits = format(k, "03b")
            print(f"    |{bits}>|1> (vertex {k}): {probs[idx] * 100:5.1f}%")
    total = sum(probs[active_indices[k]] for k in range(8))
    print(f"  Sum (active): {total:.4f}")

    # Hold final
    for _ in range(int(HOLD_FINAL * FRAME_RATE)):
        scene.capture(t)
        t += dt

    return scene


def _animate_gate_by_gate(
    scene,
    spheres,
    sphere_ids,
    centroid_sphere,
    positions,
    snapshots,
    active_indices,
    t,
    dt,
):
    """Animate each gate individually with phase colors, centroid, and gate discs."""
    trail_points = []
    trail_eid = None

    initial_centroid = compute_centroid(snapshots[0][1], positions, active_indices)
    trail_points.append(initial_centroid.copy())

    for step_idx in range(1, len(snapshots)):
        label, state_after, affected = snapshots[step_idx]
        state_before = snapshots[step_idx - 1][1]

        is_phase_gate = affected is not None and len(affected) > 0
        magnitudes_unchanged = is_phase_gate and all(
            abs(abs(state_after[i]) - abs(state_before[i])) < 1e-10 for i in range(N_STATES)
        )

        if step_idx <= 3:
            phase_label = "Phase 1"
        elif step_idx <= 6:
            phase_label = "Phase 2"
        else:
            phase_label = "Phase 3"
        print(f"  {phase_label}: {label}")

        is_entangling, disc_normal = classify_gate(label)
        centroid_now = compute_centroid(state_before, positions, active_indices)

        disc_color = COLOR_DISC_ENTANGLING if is_entangling else COLOR_DISC_LOCAL
        disc = create_disc_mesh(centroid_now, disc_normal, radius=0.5)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        if magnitudes_unchanged:
            n_frames = int(DURATION_CU_PULSE * FRAME_RATE)
            affected_vertices = set()
            if affected:
                for i in affected:
                    if i & 1:
                        affected_vertices.add(i >> 1)

            for frame in range(n_frames):
                progress = (frame + 1) / n_frames
                pulse = breathing_pulse(progress)

                for k in range(8):
                    idx = active_indices[k]
                    interp_amp = state_before[idx] + progress * (state_after[idx] - state_before[idx])
                    base_radius = RADIUS_BASE + abs(interp_amp) * RADIUS_SCALE
                    if k in affected_vertices:
                        radius = base_radius * pulse
                    else:
                        radius = base_radius
                    update_sphere(spheres[k], positions[k], radius)
                    set_sphere_color(scene, sphere_ids[k], phase_to_color(interp_amp))

                interp_state = state_before + progress * (state_after - state_before)
                centroid = compute_centroid(interp_state, positions, active_indices)
                update_sphere(centroid_sphere, tuple(centroid), 0.05)

                scene.capture(t)
                t += dt
        else:
            n_frames = int(DURATION_GATE * FRAME_RATE)
            for frame in range(n_frames):
                progress = ease_in_out_cubic((frame + 1) / n_frames)

                for k in range(8):
                    idx = active_indices[k]
                    interp_amp = state_before[idx] + progress * (state_after[idx] - state_before[idx])
                    radius = RADIUS_BASE + abs(interp_amp) * RADIUS_SCALE
                    update_sphere(spheres[k], positions[k], radius)
                    set_sphere_color(scene, sphere_ids[k], phase_to_color(interp_amp))

                interp_state = state_before + progress * (state_after - state_before)
                centroid = compute_centroid(interp_state, positions, active_indices)
                update_sphere(centroid_sphere, tuple(centroid), 0.05)

                scene.capture(t)
                t += dt

        scene.remove(disc_id)

        end_centroid = compute_centroid(state_after, positions, active_indices)
        trail_points.append(end_centroid.copy())
        if trail_eid is not None:
            scene.remove(trail_eid)
        if len(trail_points) >= 2:
            trail_mesh = create_trail_mesh(trail_points)
            trail_eid = scene.add(trail_mesh, color=COLOR_TRAIL, opacity=0.5)

        for _ in range(int(PAUSE_BETWEEN * FRAME_RATE)):
            scene.capture(t)
            t += dt

    return t


def _animate_phase_by_phase(
    scene,
    spheres,
    sphere_ids,
    centroid_sphere,
    positions,
    snapshots,
    active_indices,
    t,
    dt,
):
    """Animate in three smooth phase transitions with phase colors and centroid."""
    phase_boundaries = [
        (0, 3, "Phase 1: Hadamard layer — creating superposition", False),
        (3, 6, "Phase 2: Controlled-U kicks — encoding phase", True),
        (6, len(snapshots) - 1, "Phase 3: Inverse QFT — concentrating amplitude", True),
    ]

    trail_points = []
    trail_eid = None

    initial_centroid = compute_centroid(snapshots[0][1], positions, active_indices)
    trail_points.append(initial_centroid.copy())

    for start_idx, end_idx, label, is_entangling in phase_boundaries:
        state_before = snapshots[start_idx][1]
        state_after = snapshots[end_idx][1]

        print(f"  {label}")

        magnitudes_unchanged = all(abs(abs(state_after[i]) - abs(state_before[i])) < 1e-10 for i in range(N_STATES))

        centroid_now = compute_centroid(state_before, positions, active_indices)
        disc_color = COLOR_DISC_ENTANGLING if is_entangling else COLOR_DISC_LOCAL
        disc_normal = array([1.0, 1.0, 1.0]) / sqrt(3)
        disc = create_disc_mesh(centroid_now, disc_normal, radius=0.5)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        if magnitudes_unchanged:
            n_frames = int(DURATION_CU_PULSE * FRAME_RATE)
            for frame in range(n_frames):
                progress = (frame + 1) / n_frames
                pulse = breathing_pulse(progress)
                for k in range(8):
                    idx = active_indices[k]
                    interp_amp = state_before[idx] + progress * (state_after[idx] - state_before[idx])
                    base_radius = RADIUS_BASE + abs(interp_amp) * RADIUS_SCALE
                    radius = base_radius * pulse
                    update_sphere(spheres[k], positions[k], radius)
                    set_sphere_color(scene, sphere_ids[k], phase_to_color(interp_amp))

                interp_state = state_before + progress * (state_after - state_before)
                centroid = compute_centroid(interp_state, positions, active_indices)
                update_sphere(centroid_sphere, tuple(centroid), 0.05)

                scene.capture(t)
                t += dt
        else:
            n_frames = int(DURATION_PHASE * FRAME_RATE)
            for frame in range(n_frames):
                progress = ease_in_out_cubic((frame + 1) / n_frames)
                for k in range(8):
                    idx = active_indices[k]
                    interp_amp = state_before[idx] + progress * (state_after[idx] - state_before[idx])
                    radius = RADIUS_BASE + abs(interp_amp) * RADIUS_SCALE
                    update_sphere(spheres[k], positions[k], radius)
                    set_sphere_color(scene, sphere_ids[k], phase_to_color(interp_amp))

                interp_state = state_before + progress * (state_after - state_before)
                centroid = compute_centroid(interp_state, positions, active_indices)
                update_sphere(centroid_sphere, tuple(centroid), 0.05)

                scene.capture(t)
                t += dt

        scene.remove(disc_id)

        end_centroid = compute_centroid(state_after, positions, active_indices)
        trail_points.append(end_centroid.copy())
        if trail_eid is not None:
            scene.remove(trail_eid)
        if len(trail_points) >= 2:
            trail_mesh = create_trail_mesh(trail_points)
            trail_eid = scene.add(trail_mesh, color=COLOR_TRAIL, opacity=0.5)

        for _ in range(int(PAUSE_BETWEEN * FRAME_RATE)):
            scene.capture(t)
            t += dt

    return t


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the QPE cube visualization."""
    parser = argparse.ArgumentParser(
        description="QPE Cube Visualization",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--exact",
        action="store_true",
        default=True,
        help="phi=1/4 — exact phase estimation (default)",
    )
    group.add_argument(
        "--leaky",
        action="store_true",
        help="phi=1/3 — spectral leakage",
    )
    group.add_argument(
        "--both",
        action="store_true",
        help="run both examples sequentially",
    )
    parser.add_argument(
        "--phase",
        action="store_true",
        help="phase-by-phase animation (faster)",
    )
    args = parser.parse_args()

    mode = "phase" if args.phase else "gate"

    if args.both:
        cases = [("Exact (phi=1/4)", 0.25), ("Leaky (phi=1/3)", 1.0 / 3.0)]
    elif args.leaky:
        cases = [("Leaky (phi=1/3)", 1.0 / 3.0)]
    else:
        cases = [("Exact (phi=1/4)", 0.25)]

    for _label, phi in cases:
        print()
        scene = create_scene(phi, mode=mode)
        print()
        print("Close window or press 'q' to exit.")
        print()
        scene.show()


if __name__ == "__main__":
    main()
