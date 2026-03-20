"""
2-Qubit Entanglement — Hypercube Visualization

Visualizes entanglement geometrically for a 2-qubit system.
A square (2D hypercube) has basis states |00>, |01>, |10>, |11> at its corners.
The quantum state is a point that moves through this 3D embedding under gate
operations. Separable states sit on a flat membrane (y=0); entanglement lifts
the point off the surface.

3D Embedding for |psi> = a|00> + b|01> + g|10> + d|11>:
  X-axis: <Z1> = P(|0*>) - P(|1*>)  (qubit 1 bias)
  Z-axis: <Z2> = P(|*0>) - P(|*1>)  (qubit 2 bias)
  Y-axis: concurrence = 2|ad - bg|   (entanglement measure)

Two modes:
  --bell   Bell round trip (default): |00> -> H*I -> CNOT -> CNOT -> H*I -> |00>
  --sweep  Continuous CRy sweep: traces parabolic arc above membrane

Run:
  uv run python -m morphis.examples.quantum.entanglement_hypercube
  uv run python -m morphis.examples.quantum.entanglement_hypercube --sweep
"""

import argparse

from numpy import (
    abs as np_abs,
    array,
    cos,
    diag,
    eye,
    kron,
    linspace,
    pi,
    sin,
    sqrt,
)
from numpy.linalg import eig, inv

from morphis.elements import euclidean_metric
from morphis.elements.surface import Surface
from morphis.elements.vector import Vector
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60
SCALE = 0.6

# Timing — Bell mode
DURATION_FADE_IN = 2.0
DURATION_GATE = 2.5
PAUSE_GATE = 1.0
HOLD_FINAL = 4.0

# Timing — Sweep mode
SWEEP_DURATION = 10.0

# Colors
COLOR_STATE = (0.25, 0.65, 0.95)  # State point — blue
COLOR_VERTEX = (0.45, 0.45, 0.5)  # Vertex spheres — grey
COLOR_EDGES = (0.55, 0.55, 0.6)  # Square edges — medium grey
COLOR_MEMBRANE = (0.3, 0.4, 0.35)  # Separable membrane — green-grey
COLOR_DISC_LOCAL = (0.3, 0.75, 0.35)  # Local gate disc — green
COLOR_DISC_ENTANGLING = (0.85, 0.25, 0.2)  # Entangling gate disc — red
COLOR_TRAIL = (0.5, 0.55, 0.65)  # Trail — blue-grey


# =============================================================================
# Quantum Simulation
# =============================================================================

# Standard gates
I2 = eye(2, dtype=complex)
H = array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)

# 4x4 composite gates
HI = kron(H, I2)  # H on qubit 1, I on qubit 2
IH = kron(I2, H)  # I on qubit 1, H on qubit 2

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


def concurrence(state):
    """Compute concurrence: 2|ad - bg| for state = [a, b, g, d]."""
    a, b, g, d = state
    return 2 * abs(a * d - b * g)


def state_to_3d(state):
    """
    Map a 2-qubit state to 3D coordinates.

    X = <Z1> = P(|0*>) - P(|1*>)   (qubit 1 bias)
    Z = <Z2> = P(|*0>) - P(|*1>)   (qubit 2 bias)
    Y = concurrence                  (entanglement)
    """
    probs = np_abs(state) ** 2
    # P(|0*>) = |a|^2 + |b|^2,  P(|1*>) = |g|^2 + |d|^2
    x = (probs[0] + probs[1]) - (probs[2] + probs[3])
    # P(|*0>) = |a|^2 + |g|^2,  P(|*1>) = |b|^2 + |d|^2
    z = (probs[0] + probs[2]) - (probs[1] + probs[3])
    y = concurrence(state)
    return array([x * SCALE, y * SCALE, z * SCALE])


def apply_gate(state, gate):
    """Apply a 4x4 gate to a 4-component state vector."""
    return gate @ state


# =============================================================================
# Trajectory & Rotation Plane
# =============================================================================


def compute_trajectory(state, gate, n_points=64):
    """
    Compute smooth trajectory through 3D embedding during gate application.

    Uses eigendecomposition: U = V D V^-1
    Intermediate: |psi(t)> = V D^t V^-1 |psi(0)> for t in [0, 1]
    """
    eigenvalues, V = eig(gate)
    V_inv = inv(V)

    coords_in_V = V_inv @ state
    points = []

    for t in linspace(0, 1, n_points):
        # D^t: raise each eigenvalue to power t
        Dt = diag(eigenvalues**t)
        state_t = V @ Dt @ coords_in_V
        points.append(state_to_3d(state_t))

    return array(points)


def fit_rotation_plane(trajectory):
    """
    Fit a plane to the trajectory points via SVD.

    Returns (center, normal, is_entangling).
    A plane is 'entangling' if its normal deviates from the Y-axis.
    """
    center = trajectory.mean(axis=0)
    centered = trajectory - center

    # SVD to find the plane
    _, _S, Vt = __import__("numpy").linalg.svd(centered)

    # Normal is the direction with smallest singular value
    normal = Vt[-1]

    # Normalize
    norm = sqrt(normal @ normal)
    if norm > 1e-10:
        normal = normal / norm

    # Check if the plane normal is close to Y-axis (membrane normal)
    y_axis = array([0.0, 1.0, 0.0])
    alignment = abs(normal @ y_axis)
    is_entangling = alignment < 0.8  # Threshold for "tilted"

    return center, normal, is_entangling


# =============================================================================
# Geometry — Spheres
# =============================================================================


def create_sphere(center, radius, n_phi=12, n_theta=8):
    """Create a UV sphere Surface at the given center."""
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
    faces = array(face_list, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def update_sphere(surface, center, radius, n_phi=12, n_theta=8):
    """Update sphere vertices in-place to new center and radius."""
    idx = 0
    for i in range(n_theta + 1):
        theta = pi * i / n_theta
        for j in range(n_phi):
            phi = 2 * pi * j / n_phi
            surface.vertices.data[idx, 0] = center[0] + radius * sin(theta) * cos(phi)
            surface.vertices.data[idx, 1] = center[1] + radius * sin(theta) * sin(phi)
            surface.vertices.data[idx, 2] = center[2] + radius * cos(theta)
            idx += 1


# =============================================================================
# Geometry — Edge Mesh
# =============================================================================


def create_edge_mesh(positions, edges):
    """Create thin quad-strip edges connecting square vertices."""
    width = 0.008

    all_verts = []
    all_faces = []
    vert_offset = 0

    for i, j in edges:
        p0 = array(positions[i])
        p1 = array(positions[j])

        direction = p1 - p0
        length = sqrt(direction @ direction)
        if length < 1e-10:
            continue

        if abs(direction[0]) < abs(direction[1]):
            perp = array([1.0, 0.0, 0.0])
        else:
            perp = array([0.0, 1.0, 0.0])

        cross = array([
            direction[1] * perp[2] - direction[2] * perp[1],
            direction[2] * perp[0] - direction[0] * perp[2],
            direction[0] * perp[1] - direction[1] * perp[0],
        ])
        cross_len = sqrt(cross @ cross)
        if cross_len < 1e-10:
            continue
        cross = cross / cross_len * width

        v0 = p0 - cross
        v1 = p0 + cross
        v2 = p1 + cross
        v3 = p1 - cross

        all_verts.extend([v0, v1, v2, v3])
        all_faces.extend([3, vert_offset, vert_offset + 1, vert_offset + 2])
        all_faces.extend([3, vert_offset, vert_offset + 2, vert_offset + 3])
        vert_offset += 4

    g = euclidean_metric(3)
    vertices = Vector(array(all_verts, dtype=float), grade=1, metric=g)
    faces = array(all_faces, dtype=int)
    return Surface(vertices=vertices, faces=faces)


# =============================================================================
# Geometry — Membrane Mesh
# =============================================================================


def create_membrane_mesh(n_grid=10):
    """Create a flat grid mesh on the XZ plane at y=0, spanning [-SCALE, SCALE]^2."""
    xs = linspace(-SCALE, SCALE, n_grid + 1)
    zs = linspace(-SCALE, SCALE, n_grid + 1)

    verts = []
    for zi in zs:
        for xi in xs:
            verts.append([xi, 0.0, zi])

    verts = array(verts, dtype=float)

    face_list = []
    for i in range(n_grid):
        for j in range(n_grid):
            v0 = i * (n_grid + 1) + j
            v1 = v0 + 1
            v2 = v0 + (n_grid + 1)
            v3 = v2 + 1
            face_list.extend([3, v0, v1, v2])
            face_list.extend([3, v1, v3, v2])

    g = euclidean_metric(3)
    vertices = Vector(verts, grade=1, metric=g)
    faces = array(face_list, dtype=int)
    return Surface(vertices=vertices, faces=faces)


# =============================================================================
# Geometry — Disc Mesh
# =============================================================================


def create_disc_mesh(center, normal, radius, n_segments=32):
    """Create a flat circular disc oriented perpendicular to normal."""
    # Build local coordinate frame on the disc
    normal = array(normal, dtype=float)
    norm = sqrt(normal @ normal)
    if norm < 1e-10:
        normal = array([0.0, 1.0, 0.0])
    else:
        normal = normal / norm

    # Find two perpendicular vectors in the disc plane
    if abs(normal[0]) < abs(normal[1]):
        u = array([1.0, 0.0, 0.0])
    else:
        u = array([0.0, 1.0, 0.0])

    # Gram-Schmidt
    u = u - (u @ normal) * normal
    u = u / sqrt(u @ u)
    v = array([
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    ])

    center = array(center, dtype=float)

    # Fan triangles: center vertex + ring vertices
    verts = [center.tolist()]
    for i in range(n_segments):
        angle = 2 * pi * i / n_segments
        pt = center + radius * (cos(angle) * u + sin(angle) * v)
        verts.append(pt.tolist())

    verts = array(verts, dtype=float)

    face_list = []
    for i in range(n_segments):
        i_next = (i % n_segments) + 1
        i_curr = i + 1
        i_next_idx = (i_next % n_segments) + 1
        if i_next_idx > n_segments:
            i_next_idx = 1
        face_list.extend([3, 0, i_curr, i_next_idx])

    g = euclidean_metric(3)
    vertices = Vector(verts, grade=1, metric=g)
    faces = array(face_list, dtype=int)
    return Surface(vertices=vertices, faces=faces)


# =============================================================================
# Geometry — Trail Mesh
# =============================================================================


def create_trail_mesh(points, width=0.006):
    """Create a thin quad-strip through sequential 3D points for trajectory trail."""
    if len(points) < 2:
        g = euclidean_metric(3)
        v = Vector(array([[0, 0, 0]] * 3, dtype=float), grade=1, metric=g)
        return Surface(vertices=v, faces=array([3, 0, 1, 2], dtype=int))

    all_verts = []
    all_faces = []
    vert_offset = 0

    # Use camera-ish direction (approximate up) for strip orientation
    up = array([0.0, 1.0, 0.0])

    for i in range(len(points) - 1):
        p0 = array(points[i])
        p1 = array(points[i + 1])
        direction = p1 - p0
        d_len = sqrt(direction @ direction)
        if d_len < 1e-10:
            continue

        # Cross product with up to get strip width direction
        cross = array([
            direction[1] * up[2] - direction[2] * up[1],
            direction[2] * up[0] - direction[0] * up[2],
            direction[0] * up[1] - direction[1] * up[0],
        ])
        c_len = sqrt(cross @ cross)
        if c_len < 1e-10:
            # Direction is parallel to up, use alternative
            alt = array([1.0, 0.0, 0.0])
            cross = array([
                direction[1] * alt[2] - direction[2] * alt[1],
                direction[2] * alt[0] - direction[0] * alt[2],
                direction[0] * alt[1] - direction[1] * alt[0],
            ])
            c_len = sqrt(cross @ cross)
            if c_len < 1e-10:
                continue
        cross = cross / c_len * width

        v0 = p0 - cross
        v1 = p0 + cross
        v2 = p1 + cross
        v3 = p1 - cross

        all_verts.extend([v0, v1, v2, v3])
        all_faces.extend([3, vert_offset, vert_offset + 1, vert_offset + 2])
        all_faces.extend([3, vert_offset, vert_offset + 2, vert_offset + 3])
        vert_offset += 4

    if not all_verts:
        g = euclidean_metric(3)
        v = Vector(array([[0, 0, 0]] * 3, dtype=float), grade=1, metric=g)
        return Surface(vertices=v, faces=array([3, 0, 1, 2], dtype=int))

    g = euclidean_metric(3)
    vertices = Vector(array(all_verts, dtype=float), grade=1, metric=g)
    faces = array(all_faces, dtype=int)
    return Surface(vertices=vertices, faces=faces)


# =============================================================================
# Square Hypercube Geometry
# =============================================================================

# Vertex positions: |00> = (+S, 0, +S), |01> = (+S, 0, -S),
#                   |10> = (-S, 0, +S), |11> = (-S, 0, -S)
VERTEX_POSITIONS = [
    (SCALE, 0.0, SCALE),  # |00>
    (SCALE, 0.0, -SCALE),  # |01>
    (-SCALE, 0.0, SCALE),  # |10>
    (-SCALE, 0.0, -SCALE),  # |11>
]

# Edges of the square (vertices differing by 1 bit)
SQUARE_EDGES = [(0, 1), (0, 2), (1, 3), (2, 3)]


# =============================================================================
# Scene — Bell Round Trip
# =============================================================================


def create_bell_scene():
    """
    Visualize the Bell round trip:
    |00> -> H*I -> |+0> -> CNOT -> Bell -> CNOT -> |+0> -> H*I -> |00>
    """
    # =========================================================================
    # Circuit definition
    # =========================================================================

    state_00 = array([1, 0, 0, 0], dtype=complex)
    gates = [
        ("H⊗I", HI),
        ("CNOT", CNOT),
        ("CNOT", CNOT),
        ("H⊗I", HI),
    ]

    # Compute states and trajectories
    states = [state_00]
    trajectories = []
    plane_infos = []

    for _name, gate in gates:
        traj = compute_trajectory(states[-1], gate)
        trajectories.append(traj)
        center, normal, is_entangling = fit_rotation_plane(traj)
        plane_infos.append((center, normal, is_entangling))
        states.append(apply_gate(states[-1], gate))

    # Console output
    print()
    print("2-Qubit Entanglement — Hypercube Visualization")
    print("=" * 48)
    print()
    print("  3D Embedding:")
    print("    X-axis: qubit 1 bias  <Z1>")
    print("    Y-axis: concurrence    (entanglement)")
    print("    Z-axis: qubit 2 bias  <Z2>")
    print()
    print("  Separable states lie on the XZ membrane (y=0)")
    print("  Entangled states rise above the membrane")
    print()

    labels = ["|00⟩ → |+0⟩", "|+0⟩ → Bell", "Bell → |+0⟩", "|+0⟩ → |00⟩"]
    descs = [
        "local gate (on membrane)",
        "entangling! (lifts off)",
        "disentangling (returns)",
        "local gate (on membrane)",
    ]
    for i, (name, _) in enumerate(gates):
        c = concurrence(states[i + 1])
        tag = descs[i]
        print(f"  {name}:  {labels[i]:16s} {tag:30s} C = {c:.2f}")

    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    # Vertex spheres (small, grey)
    vertex_spheres = []
    for pos in VERTEX_POSITIONS:
        s = create_sphere(pos, 0.035, n_phi=8, n_theta=6)
        vertex_spheres.append(s)

    # Edge mesh
    edge_mesh = create_edge_mesh(VERTEX_POSITIONS, SQUARE_EDGES)

    # Membrane
    membrane = create_membrane_mesh()

    # State point sphere (larger, blue)
    start_pos = state_to_3d(state_00)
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

    # Add membrane
    scene.add(membrane, color=COLOR_MEMBRANE, opacity=0.12, show_edges=True)

    # Add edges
    scene.add(edge_mesh, color=COLOR_EDGES, opacity=0.6)

    # Add vertex spheres
    for s in vertex_spheres:
        scene.add(s, color=COLOR_VERTEX, opacity=0.6)

    # Add state point
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    # Lighting
    scene.add_light(position=(4, -3, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

    # Camera — angled to see the membrane and vertical lift
    scene.camera(
        position=(2.5, 2.0, 2.5),
        focal_point=(0, 0.3, 0),
    )

    # =========================================================================
    # Animation
    # =========================================================================

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in + hold
    for _ in range(int(DURATION_FADE_IN * FRAME_RATE)):
        scene.capture(t)
        t += dt

    # Animate each gate
    for gate_idx, (_name, _gate) in enumerate(gates):
        traj = trajectories[gate_idx]
        center, normal, is_entangling = plane_infos[gate_idx]

        # Add rotation plane disc
        disc_color = COLOR_DISC_ENTANGLING if is_entangling else COLOR_DISC_LOCAL
        disc = create_disc_mesh(center, normal, radius=0.5)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        # Add trail mesh
        trail = create_trail_mesh(traj)
        trail_id = scene.add(trail, color=COLOR_TRAIL, opacity=0.4)

        # Animate state point along trajectory
        n_frames = int(DURATION_GATE * FRAME_RATE)
        for frame in range(n_frames):
            progress = ease_in_out_cubic((frame + 1) / n_frames)

            # Map progress to trajectory index
            traj_idx = int(progress * (len(traj) - 1))
            traj_idx = min(traj_idx, len(traj) - 1)
            pos = traj[traj_idx]

            update_sphere(state_sphere, tuple(pos), 0.06)
            scene.capture(t)
            t += dt

        # Pause with disc visible
        for _ in range(int(PAUSE_GATE * FRAME_RATE)):
            scene.capture(t)
            t += dt

        # Remove disc and trail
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
    Visualize continuous CRy sweep from |+0> state.

    CRy(theta) for theta sweeping 0 -> 2pi.
    Concurrence = sin(theta/2), peaking at theta=pi (Bell state).
    State traces a parabolic arc above the membrane.
    """
    # Start state: |+0> = (|00> + |10>) / sqrt(2)
    state_plus0 = array([1, 0, 1, 0], dtype=complex) / sqrt(2)

    # Console output
    print()
    print("2-Qubit Entanglement — Continuous CRy Sweep")
    print("=" * 48)
    print()
    print("  3D Embedding:")
    print("    X-axis: qubit 1 bias  <Z1>")
    print("    Y-axis: concurrence    (entanglement)")
    print("    Z-axis: qubit 2 bias  <Z2>")
    print()
    print("  Starting from |+0⟩ (edge midpoint)")
    print("  Applying CRy(θ) for θ: 0 → 2π")
    print("  Concurrence = sin(θ/2), peak at θ=π (Bell state)")
    print()

    # Precompute full trajectory
    n_sweep = 256
    thetas = linspace(0, 2 * pi, n_sweep)
    sweep_states = []
    sweep_positions = []

    for theta in thetas:
        gate = cry_gate(theta)
        s = apply_gate(state_plus0, gate)
        sweep_states.append(s)
        sweep_positions.append(state_to_3d(s))

    sweep_positions = array(sweep_positions)

    # =========================================================================
    # Create visual elements
    # =========================================================================

    vertex_spheres = []
    for pos in VERTEX_POSITIONS:
        s = create_sphere(pos, 0.035, n_phi=8, n_theta=6)
        vertex_spheres.append(s)

    edge_mesh = create_edge_mesh(VERTEX_POSITIONS, SQUARE_EDGES)
    membrane = create_membrane_mesh()

    start_pos = sweep_positions[0]
    state_sphere = create_sphere(tuple(start_pos), 0.06)

    # Full arc trail
    trail = create_trail_mesh(sweep_positions)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=LARGE_SQUARE,
        show_basis=False,
    )

    scene.add(membrane, color=COLOR_MEMBRANE, opacity=0.12, show_edges=True)
    scene.add(edge_mesh, color=COLOR_EDGES, opacity=0.6)
    for s in vertex_spheres:
        scene.add(s, color=COLOR_VERTEX, opacity=0.6)
    scene.add(trail, color=COLOR_TRAIL, opacity=0.25)
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    scene.add_light(position=(4, -3, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(2.5, 2.0, 2.5),
        focal_point=(0, 0.3, 0),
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
    """Run the entanglement hypercube visualization."""
    parser = argparse.ArgumentParser(
        description="2-Qubit Entanglement — Hypercube Visualization",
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
