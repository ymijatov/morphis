"""
Bloch Sphere — Single-Qubit Grover's Algorithm

Visualizes a minimal Grover's search (1 qubit, 2 states, 1 marked) as
rotations on the Bloch sphere. Each quantum gate is a rotor in geometric
algebra, applied via the sandwich product.

The circuit: H → Z → H

    H : Hadamard — π rotation around (x+z)/√2 axis
    Z : Pauli-Z  — π rotation around z-axis (oracle: phase flip of |1⟩)
    H : Hadamard — π rotation around (x+z)/√2 axis

Net effect: |0⟩ → |1⟩. The marked state is found with 100% probability
in one Grover iteration. The Bloch vector traces a path from north pole
to south pole through three rotor operations.

Bloch sphere mapping:
    |0⟩ = north pole = (0, 0, +1)
    |1⟩ = south pole = (0, 0, -1)
    |+⟩ = equator +x = (+1, 0, 0)
    |−⟩ = equator -x = (-1, 0, 0)

Run: uv run python -m morphis.examples.quantum.grover_bloch_1q
"""

from numpy import array, asarray, cos, diff, pi, sin

from morphis.elements import Frame, basis_vectors, euclidean_metric
from morphis.elements.surface import Surface
from morphis.elements.vector import Vector
from morphis.operations import unit
from morphis.transforms import rotor
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import SMALL_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60
DURATION_FADE_IN = 1.0
DURATION_GATE = 2.0
PAUSE_BETWEEN = 0.8
HOLD_FINAL = 2.0

# Colors
COLOR_STATE = (0.9, 0.25, 0.2)  # State vector — warm red
COLOR_SPHERE = (0.35, 0.4, 0.45)  # Bloch sphere — muted steel
COLOR_Z_AXIS = (0.3, 0.7, 0.4)  # |0⟩ / |1⟩ axis — green
COLOR_X_AXIS = (0.7, 0.3, 0.3)  # |+⟩ / |−⟩ axis — red

SPHERE_OPACITY = 0.15
AXIS_SCALE = 1.3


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
# Sphere Surface
# =============================================================================


def create_bloch_sphere() -> Surface:
    """
    Create a unit sphere as a Morphis Surface.

    UV sphere with triangular faces for rendering as the
    semi-transparent Bloch sphere.
    """
    n_phi = 32
    n_theta = 24

    verts = []
    for i in range(n_theta + 1):
        theta = pi * i / n_theta
        for j in range(n_phi):
            phi = 2 * pi * j / n_phi
            verts.append([sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)])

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
    Animate single-qubit Grover's as rotations on the Bloch sphere.

    Three gates, each a π rotation (rotor in GA):
        H: |0⟩ → |+⟩    (north pole to equator)
        Z: |+⟩ → |−⟩    (oracle: phase flip)
        H: |−⟩ → |1⟩    (equator to south pole)

    The state vector traces a path on the sphere surface,
    arriving at the marked state |1⟩ with certainty.

    Returns:
        Configured Scene ready for show() or export().
    """
    print("Bloch Sphere — Single-Qubit Grover's Algorithm")
    print("=" * 50)
    print()
    print("  |0⟩  north pole  (start)")
    print("   H → |+⟩  equator     (superposition)")
    print("   Z → |−⟩  equator     (oracle: phase flip)")
    print("   H → |1⟩  south pole  (marked state found)")
    print()

    # =========================================================================
    # Geometric algebra
    # =========================================================================

    g = euclidean_metric(3)
    e1, e2, e3 = basis_vectors(g)

    # Gate bivectors (plane of rotation = perpendicular to rotation axis)
    #
    # Pauli-Z: π around z-axis → bivector in xy-plane
    B_z = unit(e1 ^ e2)
    #
    # Hadamard: π around (x+z)/√2 axis
    # Perpendicular plane contains e2 and (e3-e1)/√2
    B_h = unit(e2 ^ (e3 - e1))

    # =========================================================================
    # Visual elements
    # =========================================================================

    sphere = create_bloch_sphere()
    state = Frame(e3 * 1.0)  # |0⟩ = north pole

    # Reference axes
    z_pos = Frame(e3 * AXIS_SCALE)
    z_neg = Frame(-e3 * AXIS_SCALE)
    x_pos = Frame(e1 * AXIS_SCALE)
    x_neg = Frame(-e1 * AXIS_SCALE)

    # =========================================================================
    # Scene
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=SMALL_SQUARE,
        show_basis=False,
    )

    scene.add(sphere, color=COLOR_SPHERE, opacity=SPHERE_OPACITY, smooth_shading=True, show_edges=True)
    scene.add(z_pos, color=COLOR_Z_AXIS)
    scene.add(z_neg, color=COLOR_Z_AXIS)
    scene.add(x_pos, color=COLOR_X_AXIS)
    scene.add(x_neg, color=COLOR_X_AXIS)
    scene.add(state, color=COLOR_STATE)

    # Lighting for 3D depth on the sphere
    scene.add_light(position=(5, -5, 5), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 3, 2), intensity=0.3, directional=True)

    for element in [sphere, z_pos, z_neg, x_pos, x_neg, state]:
        scene.fade_in(element, t=0.0, duration=DURATION_FADE_IN)

    scene.camera(
        position=(3, -2, 2),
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
    # Gate animations
    # =========================================================================

    gates = [
        ("H", B_h, pi, "|0⟩ → |+⟩   Hadamard: create superposition"),
        ("Z", B_z, pi, "|+⟩ → |−⟩   Pauli-Z: oracle (phase flip |1⟩)"),
        ("H", B_h, pi, "|−⟩ → |1⟩   Hadamard: marked state revealed"),
    ]

    for gate_name, bivector, angle, description in gates:
        print(f"  {gate_name}: {description}")

        d_angles = compute_delta_angles(DURATION_GATE, angle)

        for d_angle in d_angles:
            M = rotor(bivector, d_angle)
            state.data[...] = state.transform(M).data
            scene.capture(t)
            t += dt

        t = capture_frames(scene, t, PAUSE_BETWEEN)

    print()

    # Hold final
    t = capture_frames(scene, t, HOLD_FINAL)

    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the Bloch sphere Grover visualization."""
    print()
    scene = create_scene()
    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
