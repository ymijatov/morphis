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
    cos,
    diag,
    eye,
    kron,
    linspace,
    pi,
    sin,
    sqrt,
    trace,
    zeros,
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
# Quantum Simulation
# =============================================================================

# Standard gates
I2 = eye(2, dtype=complex)
H = array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)

# 8x8 composite gates for 3 qubits
# H on qubit 0: H ⊗ I ⊗ I
H3 = kron(kron(H, I2), I2)

# CNOT on q0→q1: |1><1| ⊗ X ⊗ I + |0><0| ⊗ I ⊗ I
_P0 = array([[1, 0], [0, 0]], dtype=complex)  # |0><0|
_P1 = array([[0, 0], [0, 1]], dtype=complex)  # |1><1|
_X = array([[0, 1], [1, 0]], dtype=complex)

CNOT01 = kron(kron(_P0, I2), I2) + kron(kron(_P1, _X), I2)

# CNOT on q1→q2: I ⊗ |1><1| ⊗ X + I ⊗ |0><0| ⊗ I
CNOT12 = kron(I2, kron(_P0, I2)) + kron(I2, kron(_P1, _X))

# Pauli Z
Z = array([[1, 0], [0, -1]], dtype=complex)


def linear_entropy(state):
    """
    Compute linear entropy S_L = 2(1 - Tr(rho_1^2)).

    Traces out qubits 1,2 to get the reduced density matrix of qubit 0.
    """
    # Reshape state as (2, 4) — qubit 0 vs qubits 1,2
    psi = array(state).reshape(2, 4)
    # Reduced density matrix of qubit 0
    rho1 = psi @ psi.conj().T
    return 2 * (1 - trace(rho1 @ rho1).real)


def state_to_3d(state):
    """
    Map a 3-qubit state to 3D coordinates via qubit expectation values.

    X = <Z1> · S, Y = <Z2> · S, Z = <Z3> · S
    """
    probs = np_abs(array(state)) ** 2

    # <Z1> = P(q0=0) - P(q0=1)
    # q0=0: indices 0,1,2,3; q0=1: indices 4,5,6,7
    z1 = sum(probs[:4]) - sum(probs[4:])

    # <Z2> = P(q1=0) - P(q1=1)
    # q1=0: indices where bit 1 is 0: 0,1,4,5; q1=1: 2,3,6,7
    z2 = (probs[0] + probs[1] + probs[4] + probs[5]) - (probs[2] + probs[3] + probs[6] + probs[7])

    # <Z3> = P(q2=0) - P(q2=1)
    # q2=0: indices where bit 2 is 0: 0,2,4,6; q2=1: 1,3,5,7
    z3 = (probs[0] + probs[2] + probs[4] + probs[6]) - (probs[1] + probs[3] + probs[5] + probs[7])

    return array([z1 * SCALE, z2 * SCALE, z3 * SCALE])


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
        Dt = diag(eigenvalues**t)
        state_t = V @ Dt @ coords_in_V
        points.append(state_to_3d(state_t))

    return array(points)


def compute_trajectory_with_entropy(state, gate, n_points=64):
    """Like compute_trajectory but also returns linear entropy at each point."""
    eigenvalues, V = eig(gate)
    V_inv = inv(V)

    coords_in_V = V_inv @ state
    points = []
    entropies = []

    for t in linspace(0, 1, n_points):
        Dt = diag(eigenvalues**t)
        state_t = V @ Dt @ coords_in_V
        points.append(state_to_3d(state_t))
        entropies.append(linear_entropy(state_t))

    return array(points), entropies


def fit_rotation_plane(trajectory):
    """
    Fit a plane to trajectory points via SVD.

    Returns (center, normal, is_entangling).
    """
    center = trajectory.mean(axis=0)
    centered = trajectory - center

    _, S, Vt = __import__("numpy").linalg.svd(centered)

    normal = Vt[-1]
    norm = sqrt(normal @ normal)
    if norm > 1e-10:
        normal = normal / norm

    # If trajectory is essentially a line (degenerate plane), pick a sensible normal
    if S[-1] < 1e-8 and S[-2] < 1e-8:
        # Trajectory is a line — use cross product with up to get normal
        direction = Vt[0]
        up = array([0.0, 1.0, 0.0])
        normal = array([
            direction[1] * up[2] - direction[2] * up[1],
            direction[2] * up[0] - direction[0] * up[2],
            direction[0] * up[1] - direction[1] * up[0],
        ])
        norm = sqrt(normal @ normal)
        if norm > 1e-10:
            normal = normal / norm
        else:
            normal = array([0.0, 0.0, 1.0])

    # Check if the motion stays on one axis (local) or cuts across (entangling)
    # Heuristic: if trajectory span is mostly along one axis, it's local
    span = trajectory.max(axis=0) - trajectory.min(axis=0)
    n_moving = sum(1 for s in span if s > 0.01)
    is_entangling = n_moving >= 2

    return center, normal, is_entangling


# =============================================================================
# Cube Geometry
# =============================================================================

# 8 vertices: |q0 q1 q2> where bit=0 -> +S, bit=1 -> -S
VERTEX_POSITIONS = []
VERTEX_LABELS = []
for i in range(8):
    q0 = (i >> 2) & 1
    q1 = (i >> 1) & 1
    q2 = i & 1
    x = SCALE if q0 == 0 else -SCALE
    y = SCALE if q1 == 0 else -SCALE
    z = SCALE if q2 == 0 else -SCALE
    VERTEX_POSITIONS.append((x, y, z))
    VERTEX_LABELS.append(f"|{q0}{q1}{q2}>")

# 12 edges: vertices differing by exactly 1 bit
CUBE_EDGES = []
for i in range(8):
    for bit in range(3):
        j = i ^ (1 << bit)
        if i < j:
            CUBE_EDGES.append((i, j))

# Label offset — push labels outward from cube center so they don't overlap spheres
LABEL_OFFSET = 0.1


def add_vertex_labels(scene):
    """Add state labels to each cube vertex via the backend."""
    for pos, label in zip(VERTEX_POSITIONS, VERTEX_LABELS, strict=False):
        # Offset label outward from origin
        ox = LABEL_OFFSET if pos[0] >= 0 else -LABEL_OFFSET
        oy = LABEL_OFFSET if pos[1] >= 0 else -LABEL_OFFSET
        oz = LABEL_OFFSET if pos[2] >= 0 else -LABEL_OFFSET
        label_pos = array([pos[0] + ox, pos[1] + oy, pos[2] + oz])
        scene._backend.add_text(label, label_pos, color=COLOR_LABEL, font_size=12)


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
    """Create thin quad-strip edges connecting cube vertices."""
    width = 0.006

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
# Geometry — Disc Mesh
# =============================================================================


def create_disc_mesh(center, normal, radius, n_segments=32):
    """Create a flat circular disc oriented perpendicular to normal."""
    normal = array(normal, dtype=float)
    norm = sqrt(normal @ normal)
    if norm < 1e-10:
        normal = array([0.0, 1.0, 0.0])
    else:
        normal = normal / norm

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

    verts = [center.tolist()]
    for i in range(n_segments):
        angle = 2 * pi * i / n_segments
        pt = center + radius * (cos(angle) * u + sin(angle) * v)
        verts.append(pt.tolist())

    verts = array(verts, dtype=float)

    face_list = []
    for i in range(n_segments):
        i_curr = i + 1
        i_next_idx = (i + 1) % n_segments + 1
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

    up = array([0.0, 1.0, 0.0])

    for i in range(len(points) - 1):
        p0 = array(points[i])
        p1 = array(points[i + 1])
        direction = p1 - p0
        d_len = sqrt(direction @ direction)
        if d_len < 1e-10:
            continue

        cross = array([
            direction[1] * up[2] - direction[2] * up[1],
            direction[2] * up[0] - direction[0] * up[2],
            direction[0] * up[1] - direction[1] * up[0],
        ])
        c_len = sqrt(cross @ cross)
        if c_len < 1e-10:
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
        traj = compute_trajectory(states[-1], gate)
        trajectories.append(traj)
        center, normal, _ = fit_rotation_plane(traj)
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

    # Vertex spheres — initial radii from |000> state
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

    # Fade in: show initial uniform amplitudes briefly
    # Start with all spheres at 1/sqrt(8) then transition to |000>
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

        # Add rotation plane disc
        disc_color = COLOR_DISC_ENTANGLING if is_ent else COLOR_DISC_LOCAL
        disc = create_disc_mesh(center, normal, radius=0.6)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        state_before = states[gate_idx]
        state_after = states[gate_idx + 1]

        # Animate vertex radii smoothly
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

        # Pause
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
        traj, entropies = compute_trajectory_with_entropy(states[-1], gate)
        trajectories.append(traj)
        entropy_traces.append(entropies)
        center, normal, _ = fit_rotation_plane(traj)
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

    # Vertex spheres (small, grey)
    vertex_spheres = []
    for pos in VERTEX_POSITIONS:
        s = create_sphere(pos, 0.03, n_phi=8, n_theta=6)
        vertex_spheres.append(s)

    edge_mesh = create_edge_mesh(VERTEX_POSITIONS, CUBE_EDGES)

    # State point sphere (larger, blue)
    start_pos = state_to_3d(state_000)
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

        # Add rotation plane disc
        disc_color = COLOR_DISC_ENTANGLING if is_ent else COLOR_DISC_LOCAL
        disc = create_disc_mesh(center, normal, radius=0.6)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        # Add trail mesh
        trail = create_trail_mesh(traj)
        trail_id = scene.add(trail, color=COLOR_TRAIL, opacity=0.4)

        # Animate state point along trajectory
        n_frames = int(DURATION_GATE * FRAME_RATE)
        for frame in range(n_frames):
            progress = ease_in_out_cubic((frame + 1) / n_frames)

            traj_idx = int(progress * (len(traj) - 1))
            traj_idx = min(traj_idx, len(traj) - 1)
            pos = traj[traj_idx]

            update_sphere(state_sphere, tuple(pos), 0.06)
            scene.capture(t)
            t += dt

        # Pause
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
