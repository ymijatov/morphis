"""
Grover's Algorithm — Hypercube Amplitude Visualization

Visualizes the 6-qubit scheduling oracle as a projected hypercube.
Each of the 64 states is a vertex of a 6-dimensional hypercube,
projected to 3D. The 12 valid shift assignments are highlighted.

During Grover's iteration, the amplitude of each state is shown as
the radius of its vertex sphere:
- Valid states grow (amplitude amplified)
- Invalid states shrink (amplitude suppressed)

The constraints:
- Alice and Bob share 6 shifts (Mon-Wed, morning and afternoon)
- Alice works at most 4 shifts (Bob works at least 2)
- Bob doesn't work on consecutive days

This produces 12 valid assignments out of 64 possible states.

Run: uv run python -m morphis.examples.quantum.grover_hypercube
"""

from numpy import (
    arcsin,
    array,
    cos,
    pi,
    sin,
    sqrt,
    zeros,
)

from morphis.elements import euclidean_metric
from morphis.elements.surface import Surface
from morphis.elements.vector import Vector
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import SMALL_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60
DURATION_FADE_IN = 1.5
DURATION_ORACLE = 2.0
DURATION_DIFFUSION = 2.0
PAUSE_BETWEEN = 0.5
PAUSE_AFTER_ITERATION = 1.0
HOLD_FINAL = 3.0

# Colors
COLOR_VALID = (0.2, 0.8, 0.35)  # Valid states — green
COLOR_INVALID = (0.4, 0.4, 0.45)  # Invalid states — muted grey
COLOR_EDGES = (0.25, 0.25, 0.3)  # Hypercube edges — dark grey

# Sphere sizing
RADIUS_BASE = 0.015  # Minimum visible radius
RADIUS_SCALE = 0.12  # Amplitude-to-radius multiplier


# =============================================================================
# Scheduling Oracle — Constraint Enumeration
# =============================================================================


def enumerate_valid_states() -> list[str]:
    """
    Enumerate the 12 valid shift assignments.

    6 qubits: q0=Mon_morn, q1=Mon_aft, q2=Tue_morn, q3=Tue_aft,
              q4=Wed_morn, q5=Wed_aft. 0=Alice, 1=Bob.

    Constraints:
    - Bob works at least 2 shifts: count('1') >= 2
    - Bob doesn't work on consecutive days: if Bob works any shift
      on day D, he works no shifts on day D±1
    """
    shifts = [format(i, "06b") for i in range(64)]

    def no_consecutive_days(s):
        mon = s[0] == "1" or s[1] == "1"
        tue = s[2] == "1" or s[3] == "1"
        wed = s[4] == "1" or s[5] == "1"
        return not (mon and tue) and not (tue and wed)

    return [s for s in shifts if s.count("1") >= 2 and no_consecutive_days(s)]


# =============================================================================
# Hypercube Projection
# =============================================================================


def hypercube_vertices_3d() -> list[tuple[float, float, float]]:
    """
    Project 64 vertices of a 6D hypercube to 3D.

    Uses an oblique projection that preserves visual separation:
    each of the 6 dimensions maps to a direction in 3D, with
    angles chosen to minimize overlap.

    Returns:
        List of 64 (x, y, z) positions.
    """
    # 6 projection axes, spread around to minimize overlap
    # Each bit contributes a displacement in 3D
    axes = [
        array([1.0, 0.0, 0.0]),  # q0: Mon morning
        array([0.7, 0.7, 0.0]),  # q1: Mon afternoon
        array([0.0, 1.0, 0.0]),  # q2: Tue morning
        array([-0.5, 0.7, 0.5]),  # q3: Tue afternoon
        array([-0.7, 0.0, 0.7]),  # q4: Wed morning
        array([-0.3, -0.5, 1.0]),  # q5: Wed afternoon
    ]

    # Scale down so the cube fits nicely
    scale = 0.5

    positions = []
    for i in range(64):
        bits = format(i, "06b")
        pos = zeros(3)
        for bit_idx, bit in enumerate(bits):
            if bit == "1":
                pos += axes[bit_idx] * scale
        positions.append(tuple(pos))

    # Center the hypercube at origin
    center = zeros(3)
    for p in positions:
        center += array(p)
    center /= 64

    return [(p[0] - center[0], p[1] - center[1], p[2] - center[2]) for p in positions]


def hypercube_edges() -> list[tuple[int, int]]:
    """
    Generate edges of the 6D hypercube.

    Two vertices are connected if they differ by exactly one bit.
    Returns list of (vertex_i, vertex_j) pairs.
    """
    edges = []
    for i in range(64):
        for bit in range(6):
            j = i ^ (1 << bit)
            if i < j:
                edges.append((i, j))
    return edges


# =============================================================================
# Grover Amplitude Evolution
# =============================================================================


def grover_amplitudes(n_states: int, m_marked: int, valid_indices: set, k: int) -> list[float]:
    """
    Compute amplitudes of all states after k Grover iterations.

    Uses the closed-form solution:
    - Marked states:   amplitude = sin((2k+1)θ) / √M
    - Unmarked states: amplitude = cos((2k+1)θ) / √(N-M)

    where θ = arcsin(√(M/N)).
    """
    theta = arcsin(sqrt(m_marked / n_states))
    angle = (2 * k + 1) * theta

    amp_marked = sin(angle) / sqrt(m_marked)
    amp_unmarked = cos(angle) / sqrt(n_states - m_marked)

    return [amp_marked if i in valid_indices else amp_unmarked for i in range(n_states)]


def grover_amplitudes_mid_oracle(
    n_states: int,
    m_marked: int,
    valid_indices: set,
    k: int,
) -> list[float]:
    """
    Compute amplitudes after k full iterations + oracle (before diffusion).

    After oracle, marked states have negated amplitude.
    """
    amps = grover_amplitudes(n_states, m_marked, valid_indices, k)
    return [-a if i in valid_indices else a for i, a in enumerate(amps)]


# =============================================================================
# Sphere Surface Creation
# =============================================================================


def create_sphere(center: tuple, radius: float, color_hint: str = "valid") -> Surface:
    """
    Create a small sphere Surface at the given center.

    Uses low-resolution sphere for performance (64 spheres on screen).
    """
    n_phi = 8
    n_theta = 6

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


def update_sphere(surface: Surface, center: tuple, radius: float) -> None:
    """
    Update sphere vertices in-place to new radius.

    Recalculates vertex positions from center and new radius.
    """
    n_phi = 8
    n_theta = 6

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
# Edge Mesh Creation
# =============================================================================


def create_edge_mesh(positions: list[tuple], edges: list[tuple[int, int]]) -> Surface:
    """
    Create thin tube-like edges connecting hypercube vertices.

    Uses flat quads aligned toward camera for lightweight edge rendering.
    Each edge is a thin rectangular strip.
    """
    width = 0.003  # Edge visual width

    all_verts = []
    all_faces = []
    vert_offset = 0

    for i, j in edges:
        p0 = array(positions[i])
        p1 = array(positions[j])

        # Create a thin strip perpendicular to the edge
        direction = p1 - p0
        length = sqrt(direction @ direction)
        if length < 1e-10:
            continue

        # Find a perpendicular direction for strip width
        if abs(direction[0]) < abs(direction[1]):
            perp = array([1.0, 0.0, 0.0])
        else:
            perp = array([0.0, 1.0, 0.0])

        # Cross product for perpendicular
        cross = array([
            direction[1] * perp[2] - direction[2] * perp[1],
            direction[2] * perp[0] - direction[0] * perp[2],
            direction[0] * perp[1] - direction[1] * perp[0],
        ])
        cross_len = sqrt(cross @ cross)
        if cross_len < 1e-10:
            continue
        cross = cross / cross_len * width

        # Four corners of the strip
        v0 = p0 - cross
        v1 = p0 + cross
        v2 = p1 + cross
        v3 = p1 - cross

        all_verts.extend([v0, v1, v2, v3])
        all_faces.extend([3, vert_offset, vert_offset + 1, vert_offset + 2])
        all_faces.extend([3, vert_offset, vert_offset + 2, vert_offset + 3])
        vert_offset += 4

    if not all_verts:
        # Return minimal surface if no edges
        g = euclidean_metric(3)
        v = Vector(array([[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=float), grade=1, metric=g)
        return Surface(vertices=v, faces=array([3, 0, 1, 2], dtype=int))

    g = euclidean_metric(3)
    vertices = Vector(array(all_verts, dtype=float), grade=1, metric=g)
    faces = array(all_faces, dtype=int)

    return Surface(vertices=vertices, faces=faces)


# =============================================================================
# Scene Construction
# =============================================================================


def create_scene():
    """
    Visualize Grover's algorithm on the 6-qubit scheduling oracle
    as an animated 3D hypercube projection.

    64 states are projected from 6D to 3D. Each state is a sphere
    whose radius represents its amplitude. The 12 valid shift
    assignments (green) grow while the 52 invalid states (grey) shrink.

    Returns:
        Configured Scene ready for show() or export().
    """
    # =========================================================================
    # Problem setup
    # =========================================================================

    valid_states = enumerate_valid_states()
    valid_set = {int(s, 2) for s in valid_states}
    n_states = 64
    m_marked = len(valid_states)

    theta = arcsin(sqrt(m_marked / n_states))
    k_opt = 1  # For M=12, N=64, optimal is 1 iteration

    print("Grover's Algorithm — Hypercube Amplitude Visualization")
    print("=" * 55)
    print("Qubits:             6")
    print(f"Total states:       {n_states}")
    print(f"Valid assignments:   {m_marked}")
    print(f"Grover angle:       θ = {theta:.4f} rad ({theta * 180 / pi:.1f}°)")
    print(f"Optimal iterations: {k_opt}")
    print()
    print("Valid states (Bob's shifts):")
    for s in valid_states:
        label = "  ".join(f"{'Bob' if b == '1' else 'Ali':>3}" for b in s)
        print(f"  {s}  [{label}]")
    print()

    # =========================================================================
    # Geometry
    # =========================================================================

    positions = hypercube_vertices_3d()
    edges = hypercube_edges()

    # Initial amplitudes: uniform superposition
    initial_amp = 1.0 / sqrt(n_states)  # 1/8

    # =========================================================================
    # Create visual elements
    # =========================================================================

    # Create spheres for each state
    spheres = []
    for i in range(n_states):
        radius = RADIUS_BASE + abs(initial_amp) * RADIUS_SCALE
        s = create_sphere(positions[i], radius)
        spheres.append(s)

    # Create edge mesh
    edge_mesh = create_edge_mesh(positions, edges)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=SMALL_SQUARE,
        show_basis=False,
    )

    # Add edges (faint)
    scene.add(edge_mesh, color=COLOR_EDGES, opacity=0.15)

    # Add spheres with appropriate colors
    for i, s in enumerate(spheres):
        color = COLOR_VALID if i in valid_set else COLOR_INVALID
        opacity = 0.9 if i in valid_set else 0.4
        scene.add(s, color=color, opacity=opacity)

    # Lighting
    scene.add_light(position=(5, -3, 5), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

    # Camera
    scene.camera(
        position=(3, -2, 2),
        focal_point=(0, 0, 0),
    )

    # =========================================================================
    # Animation
    # =========================================================================

    t = 0.0
    dt = 1.0 / FRAME_RATE

    # Fade in
    for _ in range(int(DURATION_FADE_IN * FRAME_RATE) + 1):
        scene.capture(t)
        t += dt

    # Hold initial state
    for _ in range(int(0.5 * FRAME_RATE)):
        scene.capture(t)
        t += dt

    # Animate Grover iteration
    n_oracle_frames = int(DURATION_ORACLE * FRAME_RATE)
    n_diffusion_frames = int(DURATION_DIFFUSION * FRAME_RATE)

    # -----------------------------------------------------------------
    # Phase 1: Oracle — marked states go negative
    # -----------------------------------------------------------------

    print("  Oracle: phase-flipping valid states...")

    amps_before = grover_amplitudes(n_states, m_marked, valid_set, 0)
    amps_after_oracle = grover_amplitudes_mid_oracle(n_states, m_marked, valid_set, 0)

    for frame in range(n_oracle_frames):
        progress = ease_in_out_cubic((frame + 1) / n_oracle_frames)

        for i in range(n_states):
            amp = amps_before[i] + progress * (amps_after_oracle[i] - amps_before[i])
            radius = RADIUS_BASE + abs(amp) * RADIUS_SCALE
            update_sphere(spheres[i], positions[i], radius)

        scene.capture(t)
        t += dt

    # Pause
    for _ in range(int(PAUSE_BETWEEN * FRAME_RATE)):
        scene.capture(t)
        t += dt

    # -----------------------------------------------------------------
    # Phase 2: Diffusion — amplitudes redistribute
    # -----------------------------------------------------------------

    print("  Diffusion: amplifying valid states...")

    amps_final = grover_amplitudes(n_states, m_marked, valid_set, 1)

    for frame in range(n_diffusion_frames):
        progress = ease_in_out_cubic((frame + 1) / n_diffusion_frames)

        for i in range(n_states):
            amp = amps_after_oracle[i] + progress * (amps_final[i] - amps_after_oracle[i])
            radius = RADIUS_BASE + abs(amp) * RADIUS_SCALE
            update_sphere(spheres[i], positions[i], radius)

        scene.capture(t)
        t += dt

    # Report final probabilities
    p_valid = sum(a**2 for i, a in enumerate(amps_final) if i in valid_set)
    p_invalid = sum(a**2 for i, a in enumerate(amps_final) if i not in valid_set)
    print()
    print(f"  P(valid)   = {p_valid * 100:.1f}%")
    print(f"  P(invalid) = {p_invalid * 100:.1f}%")

    # Hold final state
    for _ in range(int(HOLD_FINAL * FRAME_RATE)):
        scene.capture(t)
        t += dt

    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the hypercube Grover visualization."""
    print()
    scene = create_scene()
    print()
    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
