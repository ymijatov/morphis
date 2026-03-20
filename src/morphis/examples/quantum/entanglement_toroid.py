"""
2-Qubit Entanglement — Toroidal Visualization

Implements the geometric state-space model from Bley, Neilson & Castaneda
(arXiv:2212.03448) where two-qubit states map to an annular toroid.

Toroidal embedding for |ψ⟩ = α|00⟩ + β|01⟩ + γ|10⟩ + δ|11⟩:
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
    abs as np_abs,
    arccos,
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
from numpy.linalg import eig, inv, svd

from morphis.elements import euclidean_metric
from morphis.elements.surface import Surface
from morphis.elements.vector import Vector
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60

# Toroid geometry
R_MAJOR = 1.2  # Distance from torus center to tube center
R_TUBE_OUTER = 0.45  # Outer surface tube radius (|s| = ½)
R_TUBE_INNER = 0.12  # Inner surface tube radius (|s| = ½)
R_TUBE_SEP = 0.285  # Separable shell tube radius (s = 0)

# Resolution
N_TUBE = 36  # Around tube cross-section
N_AXIS = 48  # Around torus major axis
N_KNOT = 256  # Points on torus knot curve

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
# Quantum Simulation
# =============================================================================

I2 = eye(2, dtype=complex)
H = array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)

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


def entanglement_s(state):
    """
    Compute entanglement parameter s = Re(αδ* − βγ*).

    For real-coefficient states this is simply αδ − βγ.
    For complex states we take the real part, which gives the
    projection onto the real cross-section of the toroid.
    """
    a, b, g, d = state
    return (a * d.conj() - b * g.conj()).real


def concurrence(state):
    """Compute concurrence: 2|αδ − βγ|."""
    return 2 * abs(entanglement_s(state))


# =============================================================================
# Toroidal Embedding
# =============================================================================


def state_to_toroid(state):
    """
    Map a 2-qubit state to 3D coordinates on the toroid.

    θ₁: qubit 1 Bloch circle angle (from reduced density matrix)
    θ₂: qubit 2 Bloch circle angle (from reduced density matrix)
    s:  entanglement parameter αδ − βγ

    The tube radius interpolates between inner and outer surfaces
    based on s ∈ [−½, +½].
    """
    probs = np_abs(array(state)) ** 2

    # Qubit 1: P(q1=0) = |α|² + |β|²
    p0_q1 = probs[0] + probs[1]
    # Qubit 2: P(q2=0) = |α|² + |γ|²
    p0_q2 = probs[0] + probs[2]

    # Bloch circle angles: 0 = |0⟩ pole, π = |1⟩ pole
    cos_t1 = max(-1.0, min(1.0, 2 * p0_q1 - 1))
    cos_t2 = max(-1.0, min(1.0, 2 * p0_q2 - 1))
    theta1 = arccos(cos_t1)
    theta2 = arccos(cos_t2)

    s = entanglement_s(state)

    # Map s to tube radius: s=0 → separable shell, s=±½ → bounding surfaces
    # Linear mapping: r_tube = R_TUBE_SEP + 2s · (R_TUBE_OUTER − R_TUBE_INNER)
    r_tube = R_TUBE_SEP + 2 * s * (R_TUBE_OUTER - R_TUBE_INNER)

    x = (R_MAJOR + r_tube * cos(theta1)) * cos(theta2)
    y = (R_MAJOR + r_tube * cos(theta1)) * sin(theta2)
    z = r_tube * sin(theta1)

    return array([x, y, z])


def state_params_str(state):
    """Return a formatted string of toroidal parameters for a state."""
    probs = np_abs(array(state)) ** 2
    p0_q1 = probs[0] + probs[1]
    p0_q2 = probs[0] + probs[2]
    cos_t1 = max(-1.0, min(1.0, 2 * p0_q1 - 1))
    cos_t2 = max(-1.0, min(1.0, 2 * p0_q2 - 1))
    theta1 = arccos(cos_t1)
    theta2 = arccos(cos_t2)
    s = entanglement_s(state)
    return f"θ₁={theta1:.2f}, θ₂={theta2:.2f}, s={s:+.3f}"


# =============================================================================
# Trajectory & Rotation Plane
# =============================================================================


def compute_trajectory(state, gate, n_points=64):
    """
    Compute smooth trajectory through toroidal embedding during gate application.

    Uses eigendecomposition: U = V D V⁻¹
    Intermediate: |ψ(t)⟩ = V D^t V⁻¹ |ψ(0)⟩ for t ∈ [0, 1]
    """
    eigenvalues, V = eig(gate)
    V_inv = inv(V)

    coords_in_V = V_inv @ state
    points = []

    for t in linspace(0, 1, n_points):
        Dt = diag(eigenvalues**t)
        state_t = V @ Dt @ coords_in_V
        points.append(state_to_toroid(state_t))

    return array(points)


def fit_gate_plane(trajectory):
    """
    Fit a plane to trajectory points via SVD.

    Returns (center, normal, is_entangling).
    Entangling gates produce trajectories that move radially
    through the toroid (changing s), while local gates stay
    on the separable shell.
    """
    center = trajectory.mean(axis=0)
    centered = trajectory - center

    _, S, Vt = svd(centered)

    normal = Vt[-1]
    norm = sqrt(normal @ normal)
    if norm > 1e-10:
        normal = normal / norm

    # Degenerate (line) trajectory — pick a sensible normal
    if S[-1] < 1e-8 and S[-2] < 1e-8:
        direction = Vt[0]
        up = array([0.0, 0.0, 1.0])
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

    # Check if trajectory spans multiple directions (entangling)
    span = trajectory.max(axis=0) - trajectory.min(axis=0)
    n_moving = sum(1 for s_val in span if s_val > 0.01)
    is_entangling = n_moving >= 2

    return center, normal, is_entangling


# =============================================================================
# Toroid Surface Generation
# =============================================================================


def create_torus_surface(r_tube, n_tube=N_TUBE, n_axis=N_AXIS):
    """
    Create a torus Surface at a given tube radius.

    θ₁ sweeps around the tube, θ₂ sweeps around the major axis.
    """
    verts = []
    for j in range(n_axis):
        phi = 2 * pi * j / n_axis
        for i in range(n_tube):
            theta = 2 * pi * i / n_tube
            x = (R_MAJOR + r_tube * cos(theta)) * cos(phi)
            y = (R_MAJOR + r_tube * cos(theta)) * sin(phi)
            z = r_tube * sin(theta)
            verts.append([x, y, z])

    verts = array(verts, dtype=float)

    faces = []
    for j in range(n_axis):
        j_next = (j + 1) % n_axis
        for i in range(n_tube):
            i_next = (i + 1) % n_tube
            v0 = j * n_tube + i
            v1 = j * n_tube + i_next
            v2 = j_next * n_tube + i
            v3 = j_next * n_tube + i_next
            faces.extend([3, v0, v1, v2])
            faces.extend([3, v1, v3, v2])

    g = euclidean_metric(3)
    vertices = Vector(array(verts, dtype=float), grade=1, metric=g)
    face_array = array(faces, dtype=int)

    return Surface(vertices=vertices, faces=face_array)


def create_torus_knot(s_value, n_points=N_KNOT):
    """
    Create a (1,1) torus knot on the toroid at given s value.

    Maximally entangled states trace closed loops that wind once around
    both angular directions — a (1,1) torus knot. For the real subspace,
    these correspond to |χ±⟩ parametrized by ξ where θ₁ = θ₂ = ξ.
    """
    r_tube = R_TUBE_SEP + 2 * s_value * (R_TUBE_OUTER - R_TUBE_INNER)

    points = []
    for i in range(n_points + 1):
        xi = 2 * pi * i / n_points
        x = (R_MAJOR + r_tube * cos(xi)) * cos(xi)
        y = (R_MAJOR + r_tube * cos(xi)) * sin(xi)
        z = r_tube * sin(xi)
        points.append([x, y, z])

    return array(points, dtype=float)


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
# Geometry — Trail Mesh & Knot Mesh
# =============================================================================


def create_trail_mesh(points, width=0.008):
    """Create a thin quad-strip through sequential 3D points for trajectory trail."""
    if len(points) < 2:
        g = euclidean_metric(3)
        v = Vector(array([[0, 0, 0]] * 3, dtype=float), grade=1, metric=g)
        return Surface(vertices=v, faces=array([3, 0, 1, 2], dtype=int))

    all_verts = []
    all_faces = []
    vert_offset = 0

    up = array([0.0, 0.0, 1.0])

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
# Geometry — Gate Disc
# =============================================================================


def create_disc_mesh(center, normal, radius, n_segments=32):
    """Create a flat circular disc oriented perpendicular to normal."""
    normal = array(normal, dtype=float)
    norm = sqrt(normal @ normal)
    if norm < 1e-10:
        normal = array([0.0, 0.0, 1.0])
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
# Scene — Bell Round Trip
# =============================================================================


def create_bell_scene():
    """
    Visualize the Bell round trip on the toroid:
    |00⟩ → H⊗I → |+0⟩ → CNOT → |Φ+⟩ (Bell) → CNOT → |+0⟩ → H⊗I → |00⟩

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
        traj = compute_trajectory(states[-1], gate)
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
        params = state_params_str(states[i + 1])
        print(f"  {name}:  {labels[i]:16s} {descs[i]:32s}")
        print(f"          {params}  C = {c_val:.2f}")

    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    # Toroid shells
    outer_torus = create_torus_surface(R_TUBE_OUTER)
    inner_torus = create_torus_surface(R_TUBE_INNER)
    separable_torus = create_torus_surface(R_TUBE_SEP)

    # Torus knot on outer surface (where Bell state |Φ+⟩ lives)
    knot_points = create_torus_knot(s_value=+0.5)
    knot_trail = create_trail_mesh(knot_points, width=0.012)

    # State point sphere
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

    # Add toroid shells
    scene.add(outer_torus, color=COLOR_OUTER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(inner_torus, color=COLOR_INNER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(separable_torus, color=COLOR_SEPARABLE, opacity=0.12, smooth_shading=True, show_edges=False)

    # Add torus knot (shows where maximally entangled states live)
    scene.add(knot_trail, color=COLOR_KNOT, opacity=0.5)

    # Add state sphere
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    # Lighting
    scene.add_light(position=(5, -5, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 3, 2), intensity=0.3, directional=True)

    # Camera: angled view of the toroid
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

        # Add rotation plane disc
        disc_color = COLOR_DISC_ENTANGLING if is_ent else COLOR_DISC_LOCAL
        disc = create_disc_mesh(center, normal, radius=0.5)
        disc_id = scene.add(disc, color=disc_color, opacity=0.2)

        # Add trail for this gate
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

        # Pause with disc visible
        for _ in range(int(PAUSE_GATE * FRAME_RATE)):
            scene.capture(t)
            t += dt

        # Remove disc (keep trail briefly, then remove)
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
    The statepoint traces a closed loop through the toroid volume,
    touching the maximally entangled outer surface at the midpoint.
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

    # Toroid shells
    outer_torus = create_torus_surface(R_TUBE_OUTER)
    inner_torus = create_torus_surface(R_TUBE_INNER)
    separable_torus = create_torus_surface(R_TUBE_SEP)

    # Torus knot
    knot_points = create_torus_knot(s_value=+0.5)
    knot_trail = create_trail_mesh(knot_points, width=0.012)

    # Full sweep trail (precomputed)
    sweep_trail = create_trail_mesh(sweep_positions, width=0.006)

    # State sphere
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

    # Toroid shells
    scene.add(outer_torus, color=COLOR_OUTER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(inner_torus, color=COLOR_INNER, opacity=0.08, smooth_shading=True, show_edges=False)
    scene.add(separable_torus, color=COLOR_SEPARABLE, opacity=0.12, smooth_shading=True, show_edges=False)

    # Torus knot and sweep trail
    scene.add(knot_trail, color=COLOR_KNOT, opacity=0.5)
    scene.add(sweep_trail, color=COLOR_TRAIL, opacity=0.25)

    # State sphere
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.9)

    # Lighting
    scene.add_light(position=(5, -5, 4), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 3, 2), intensity=0.3, directional=True)

    # Camera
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
