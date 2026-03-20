"""
Six-Qubit Bloch Spheres — Scheduling Oracle Gates

Visualizes the gate-level operations of the 6-qubit scheduling oracle
using six Bloch spheres side by side. Each sphere represents one qubit:

    q0: Mon morning    q1: Mon afternoon
    q2: Tue morning    q3: Tue afternoon
    q4: Wed morning    q5: Wed afternoon

The animation shows:
1. Hadamard layer: all 6 qubits rotate from |0⟩ to |+⟩ (superposition)
2. Oracle X gates: for one example valid state (110000 = both Mon to Bob),
   the zero-bits (q2-q5) get X gates before the multi-controlled flip
3. Uncomputation: X gates reverse, restoring qubits

Each gate is a rotor in geometric algebra applied via sandwich product.
Qubit labels and shift assignments are shown for context.

Run: uv run python -m morphis.examples.quantum.grover_bloch_6q
"""

from numpy import array, asarray, cos, diff, pi, sin

from morphis.elements import Frame, basis_vectors, euclidean_metric
from morphis.elements.surface import Surface
from morphis.elements.vector import Vector
from morphis.operations import unit
from morphis.transforms import rotor
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60
DURATION_FADE_IN = 1.0
DURATION_GATE = 1.5
PAUSE_BETWEEN_GATES = 0.5
PAUSE_BETWEEN_PHASES = 1.2
HOLD_FINAL = 2.0

# Layout: 6 spheres in a row
SPHERE_SPACING = 1.8
SPHERE_RADIUS = 0.6

# Colors
COLOR_STATE = (0.9, 0.25, 0.2)  # State vectors — warm red
COLOR_SPHERE = (0.35, 0.4, 0.45)  # Sphere wireframe — steel
COLOR_ACTIVE = (0.95, 0.8, 0.2)  # Active gate highlight — gold
COLOR_Z_AXIS = (0.3, 0.65, 0.4)  # Z axis — green
COLOR_X_AXIS = (0.65, 0.3, 0.3)  # X axis — red

SPHERE_OPACITY = 0.15
AXIS_SCALE = 0.85

# Qubit labels
QUBIT_LABELS = [
    "q0: Mon AM",
    "q1: Mon PM",
    "q2: Tue AM",
    "q3: Tue PM",
    "q4: Wed AM",
    "q5: Wed PM",
]


# =============================================================================
# Animation Helpers
# =============================================================================


def compute_delta_angles(duration: float, total_angle: float) -> list[float]:
    """Pre-compute incremental angles for eased rotation."""
    n = int(duration * FRAME_RATE)
    angles = [total_angle * ease_in_out_cubic((i + 1) / n) for i in range(n)]
    return list(diff([0.0] + angles))


def capture_frames(scene, t: float, duration: float) -> float:
    """Capture static frames for a pause. Returns updated time."""
    dt = 1.0 / FRAME_RATE
    for _ in range(int(duration * FRAME_RATE)):
        scene.capture(t)
        t += dt
    return t


# =============================================================================
# Bloch Sphere Mesh
# =============================================================================


def create_sphere_mesh(center: array, radius: float) -> Surface:
    """Create a wireframe-style Bloch sphere at given center."""
    n_phi = 16
    n_theta = 12

    verts = []
    for i in range(n_theta + 1):
        theta = pi * i / n_theta
        for j in range(n_phi):
            phi = 2 * pi * j / n_phi
            x = center[0] + radius * sin(theta) * cos(phi)
            y = center[1] + radius * sin(theta) * sin(phi)
            z = center[2] + radius * cos(theta)
            verts.append([x, y, z])

    verts = array(verts, dtype=float)

    face_list = []
    for i in range(n_theta):
        for j in range(n_phi):
            j_next = (j + 1) % n_phi
            v0 = i * n_phi + j
            v1 = i * n_phi + j_next
            v2 = (i + 1) * n_phi + j
            v3 = (i + 1) * n_phi + j_next
            face_list.extend([3, v0, v1, v2])
            face_list.extend([3, v1, v3, v2])

    g = euclidean_metric(3)
    vertices = Vector(verts, grade=1, metric=g)
    faces = asarray(face_list, dtype=int)

    return Surface(vertices=vertices, faces=faces)


# =============================================================================
# Scene Construction
# =============================================================================


def create_scene():
    """
    Animate the scheduling oracle gates on six Bloch spheres.

    Phase 1 — Hadamard layer:
        All 6 qubits: |0⟩ → |+⟩ simultaneously.
        Each H is a π rotation around (x+z)/√2 axis.

    Phase 2 — Oracle check for state 110000 (both Mon shifts to Bob):
        X gates on q2, q3, q4, q5 (the zero-bits).
        Each X is a π rotation around x-axis.
        These flip |+⟩ states to prepare for multi-controlled gate.

    Phase 3 — Uncomputation:
        X gates reverse on q2, q3, q4, q5.
        Qubits return to |+⟩ state.

    Returns:
        Configured Scene ready for show() or export().
    """
    print("Six-Qubit Bloch Spheres — Scheduling Oracle Gates")
    print("=" * 55)
    print()
    print("  Layout: 6 Bloch spheres, one per shift qubit")
    print()
    for label in QUBIT_LABELS:
        print(f"    {label}")
    print()
    print("  Example state: 110000 (Bob works both Monday shifts)")
    print()

    # =========================================================================
    # Geometric algebra: 3D space for each Bloch sphere
    # =========================================================================

    g = euclidean_metric(3)
    e1, e2, e3 = basis_vectors(g)

    # Gate bivectors
    B_x = unit(e2 ^ e3)  # Pauli-X: rotation in yz-plane
    B_h = unit(e2 ^ (e3 - e1))  # Hadamard: rotation around (x+z)/√2

    # =========================================================================
    # Create 6 sphere setups
    # =========================================================================

    # Center positions for each sphere (spread along x-axis)
    centers = []
    for i in range(6):
        x_offset = (i - 2.5) * SPHERE_SPACING
        centers.append(array([x_offset, 0.0, 0.0]))

    # Each qubit has:
    #   - A wireframe sphere (Surface)
    #   - A state vector (Frame) — this gets rotated
    #   - Z-axis reference (Frame)
    #   - X-axis reference (Frame)

    sphere_meshes = []
    state_vecs = []
    z_axes = []
    x_axes = []

    for i in range(6):
        c = centers[i]

        # Bloch sphere mesh
        mesh = create_sphere_mesh(c, SPHERE_RADIUS)
        sphere_meshes.append(mesh)

        # State vector: starts at |0⟩ = +z, offset to sphere center
        # We store vectors relative to origin for rotation,
        # then the visual offset is handled by the sphere position
        state = Frame(e3 * SPHERE_RADIUS * 0.95)
        state_vecs.append(state)

        # Reference axes (shorter, for visual context)
        z_ax = Frame(e3 * (SPHERE_RADIUS * AXIS_SCALE))
        x_ax = Frame(e1 * (SPHERE_RADIUS * AXIS_SCALE))
        z_axes.append(z_ax)
        x_axes.append(x_ax)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=(2400, 1000),
        show_basis=False,
    )

    # Add sphere meshes
    for mesh in sphere_meshes:
        scene.add(mesh, color=COLOR_SPHERE, opacity=SPHERE_OPACITY, show_edges=True)

    # Add axes and state vectors with origin offsets
    for i in range(6):
        c = centers[i]
        origin = tuple(c)
        scene.add(z_axes[i], color=COLOR_Z_AXIS, origin=origin)
        scene.add(x_axes[i], color=COLOR_X_AXIS, origin=origin)
        scene.add(state_vecs[i], color=COLOR_STATE, origin=origin)

    # Fade in all
    for mesh in sphere_meshes:
        scene.fade_in(mesh, t=0.0, duration=DURATION_FADE_IN)
    for i in range(6):
        scene.fade_in(z_axes[i], t=0.0, duration=DURATION_FADE_IN)
        scene.fade_in(x_axes[i], t=0.0, duration=DURATION_FADE_IN)
        scene.fade_in(state_vecs[i], t=0.0, duration=DURATION_FADE_IN)

    # Lighting
    scene.add_light(position=(8, -5, 8), intensity=0.7, directional=True)
    scene.add_light(position=(-5, 5, 3), intensity=0.3, directional=True)

    # Camera: wide view to see all 6 spheres
    scene.camera(
        position=(0, -8, 6),
        focal_point=(0, 0, 0),
    )

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in
    for _ in range(int(DURATION_FADE_IN * FRAME_RATE) + 1):
        scene.capture(t)
        t += dt

    t = capture_frames(scene, t, 0.5)

    # =========================================================================
    # Phase 1: Hadamard layer — all 6 qubits simultaneously
    #
    # H: π rotation around (x+z)/√2 → |0⟩ (north) to |+⟩ (equator +x)
    # =========================================================================

    print("  Phase 1: H⊗6 — creating superposition")

    d_angles = compute_delta_angles(DURATION_GATE, pi)

    for d_angle in d_angles:
        M = rotor(B_h, d_angle)
        for i in range(6):
            state_vecs[i].data[...] = state_vecs[i].transform(M).data
        scene.capture(t)
        t += dt

    print("           All qubits: |0⟩ → |+⟩")
    t = capture_frames(scene, t, PAUSE_BETWEEN_PHASES)

    # =========================================================================
    # Phase 2: Oracle X gates for state 110000
    #
    # State 110000: q0=1, q1=1, q2=0, q3=0, q4=0, q5=0
    # Need X on zero-bits: q2, q3, q4, q5
    # X: π rotation around x-axis
    # =========================================================================

    oracle_qubits = [2, 3, 4, 5]  # Zero-bits of 110000

    print(f"  Phase 2: Oracle X gates on q{oracle_qubits}")
    print("           Checking state 110000 (Bob works both Monday shifts)")

    d_angles = compute_delta_angles(DURATION_GATE, pi)

    for d_angle in d_angles:
        M = rotor(B_x, d_angle)
        for qi in oracle_qubits:
            state_vecs[qi].data[...] = state_vecs[qi].transform(M).data
        scene.capture(t)
        t += dt

    print("           q2-q5: |+⟩ → X|+⟩")
    t = capture_frames(scene, t, PAUSE_BETWEEN_PHASES)

    # =========================================================================
    # Phase 3: Uncomputation — X gates reverse
    #
    # Same X gates again (X is self-inverse)
    # =========================================================================

    print("  Phase 3: Uncompute X gates on q2-q5")

    d_angles = compute_delta_angles(DURATION_GATE, pi)

    for d_angle in d_angles:
        M = rotor(B_x, d_angle)
        for qi in oracle_qubits:
            state_vecs[qi].data[...] = state_vecs[qi].transform(M).data
        scene.capture(t)
        t += dt

    print("           q2-q5 restored")
    t = capture_frames(scene, t, PAUSE_BETWEEN_PHASES)

    # =========================================================================
    # Phase 4: Diffusion Hadamard layer
    # =========================================================================

    print("  Phase 4: H⊗6 — diffusion Hadamard layer")

    d_angles = compute_delta_angles(DURATION_GATE, pi)

    for d_angle in d_angles:
        M = rotor(B_h, d_angle)
        for i in range(6):
            state_vecs[i].data[...] = state_vecs[i].transform(M).data
        scene.capture(t)
        t += dt

    print("           All qubits rotated")

    # Hold final
    t = capture_frames(scene, t, HOLD_FINAL)

    print()
    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the six-qubit Bloch sphere visualization."""
    print()
    scene = create_scene()
    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
