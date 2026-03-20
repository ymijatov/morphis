"""
Geometric embeddings for quantum state visualization.

Maps quantum state vectors to 3D coordinates for different visualization
geometries: Bloch sphere (1-qubit), hypercube (n-qubit), cube (3-qubit
entanglement), and toroid (2-qubit entanglement).

The toroidal embedding implements the state-space model from:

    Chang, Roccaforte, Xu & Cadden-Zimansky, "Geometric Visualizations
    of Single and Entangled Qubits," arXiv:2212.03448 (2022).
    https://arxiv.org/abs/2212.03448
"""

from numpy import (
    abs as np_abs,
    angle as np_angle,
    arccos,
    arcsin,
    array,
    conj,
    cos,
    exp as np_exp,
    linspace as np_linspace,
    meshgrid,
    pi,
    sin,
    sqrt,
    zeros,
)


# =============================================================================
# Toroidal embedding (2-qubit)
# =============================================================================

# Toroid geometry constants (from the paper's parametrization)
R_MAJOR = 1.2  # Distance from torus center to tube center
R_TUBE_OUTER = 0.45  # Outer surface tube radius (|s| = ½)
R_TUBE_INNER = 0.12  # Inner surface tube radius (|s| = ½)
R_TUBE_SEP = 0.285  # Separable shell tube radius (s = 0)


def entanglement_s(state):
    """
    Compute entanglement parameter s = Re(αδ* − βγ*).

    For |ψ⟩ = α|00⟩ + β|01⟩ + γ|10⟩ + δ|11⟩, the parameter s determines
    radial position in the toroid. Key identity: r² + |s|² = (½)².

    Ref: Chang, Roccaforte, Xu & Cadden-Zimansky (arXiv:2212.03448), Section 3.
    """
    a, b, g, d = state
    return (a * d.conj() - b * g.conj()).real


def concurrence(state):
    """Compute concurrence C = 2|αδ − βγ| for a 2-qubit pure state."""
    return 2 * abs(entanglement_s(state))


def state_to_toroid(state):
    """
    Map a 2-qubit state to 3D coordinates on the toroid.

    Embedding from Chang, Roccaforte, Xu & Cadden-Zimansky (arXiv:2212.03448):
        θ₁: qubit 1 Bloch circle angle → tube cross-section angle
        θ₂: qubit 2 Bloch circle angle → major axis angle
        s:  entanglement parameter αδ − βγ → radial depth

    Three concentric shells:
        Outer (s = +½): maximally entangled, torus knot orbits
        Separable (s = 0): product states
        Inner (s = −½): maximally entangled, torus knot orbits

    Args:
        state: 4-element complex vector [α, β, γ, δ].

    Returns:
        3D array [x, y, z] on the toroid.
    """
    probs = np_abs(array(state)) ** 2

    # Qubit 1: P(q1=0) = |α|² + |β|²
    p0_q1 = probs[0] + probs[1]
    # Qubit 2: P(q2=0) = |α|² + |γ|²
    p0_q2 = probs[0] + probs[2]

    # Bloch circle angles
    cos_t1 = max(-1.0, min(1.0, 2 * p0_q1 - 1))
    cos_t2 = max(-1.0, min(1.0, 2 * p0_q2 - 1))
    theta1 = arccos(cos_t1)
    theta2 = arccos(cos_t2)

    s = entanglement_s(state)

    # Map s to tube radius
    r_tube = R_TUBE_SEP + 2 * s * (R_TUBE_OUTER - R_TUBE_INNER)

    x = (R_MAJOR + r_tube * cos(theta1)) * cos(theta2)
    y = (R_MAJOR + r_tube * cos(theta1)) * sin(theta2)
    z = r_tube * sin(theta1)

    return array([x, y, z])


def toroid_params_str(state):
    """Return formatted string of toroidal parameters for a state."""
    probs = np_abs(array(state)) ** 2
    p0_q1 = probs[0] + probs[1]
    p0_q2 = probs[0] + probs[2]
    cos_t1 = max(-1.0, min(1.0, 2 * p0_q1 - 1))
    cos_t2 = max(-1.0, min(1.0, 2 * p0_q2 - 1))
    theta1 = arccos(cos_t1)
    theta2 = arccos(cos_t2)
    s = entanglement_s(state)
    return f"θ₁={theta1:.2f}, θ₂={theta2:.2f}, s={s:+.3f}"


def create_torus_surface(r_tube, n_tube=36, n_axis=48):
    """
    Create a torus Surface at a given tube radius.

    Args:
        r_tube: Tube cross-section radius.
        n_tube: Segments around tube.
        n_axis: Segments around major axis.

    Returns:
        Surface mesh for the torus.
    """
    from morphis.elements import euclidean_metric
    from morphis.elements.surface import Surface
    from morphis.elements.vector import Vector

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


def create_torus_knot(s_value, n_points=256):
    """
    Create a (1,1) torus knot on the toroid at given s value.

    Maximally entangled states trace (1,1) torus knots — closed loops
    that wind once around both angular directions. These correspond to
    the Bell state family parametrized by ξ where θ₁ = θ₂ = ξ.

    Ref: Chang, Roccaforte, Xu & Cadden-Zimansky (arXiv:2212.03448), Section 4.

    Args:
        s_value: Entanglement parameter (±0.5 for maximally entangled).
        n_points: Curve resolution.

    Returns:
        Array of shape (n_points+1, 3).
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
# Cube embedding (3-qubit entanglement)
# =============================================================================


def state_to_cube(state, scale=0.6):
    """
    Map a 3-qubit state to 3D coordinates via qubit expectation values.

    X = <Z₁> · scale, Y = <Z₂> · scale, Z = <Z₃> · scale

    Separable states live on the cube surface.
    Entangled states are pulled toward the interior.
    GHZ = (|000⟩ + |111⟩)/√2 maps to the cube center (0,0,0).

    Args:
        state: 8-element complex vector.
        scale: Cube half-edge length.

    Returns:
        3D array [x, y, z].
    """
    probs = np_abs(array(state)) ** 2

    # <Z1> = P(q0=0) - P(q0=1)
    z1 = sum(probs[:4]) - sum(probs[4:])
    # <Z2> = P(q1=0) - P(q1=1)
    z2 = (probs[0] + probs[1] + probs[4] + probs[5]) - (probs[2] + probs[3] + probs[6] + probs[7])
    # <Z3> = P(q2=0) - P(q2=1)
    z3 = (probs[0] + probs[2] + probs[4] + probs[6]) - (probs[1] + probs[3] + probs[5] + probs[7])

    return array([z1 * scale, z2 * scale, z3 * scale])


def linear_entropy(state):
    """
    Compute linear entropy S_L = 2(1 − Tr(ρ₁²)).

    Traces out qubits 1,2 to get the reduced density matrix of qubit 0.
    """
    from numpy import trace

    psi = array(state).reshape(2, 4)
    rho1 = psi @ psi.conj().T
    return 2 * (1 - trace(rho1 @ rho1).real)


def cube_vertices(scale=0.6):
    """
    Generate 8 cube vertex positions and labels for 3-qubit states.

    Returns:
        Tuple of (positions, labels) where positions is a list of
        (x, y, z) tuples and labels is a list of strings like "|000⟩".
    """
    positions = []
    labels = []
    for i in range(8):
        q0 = (i >> 2) & 1
        q1 = (i >> 1) & 1
        q2 = i & 1
        x = scale if q0 == 0 else -scale
        y = scale if q1 == 0 else -scale
        z = scale if q2 == 0 else -scale
        positions.append((x, y, z))
        labels.append(f"|{q0}{q1}{q2}>")
    return positions, labels


def cube_edges():
    """Generate 12 cube edges (vertex pairs differing by 1 bit)."""
    edges = []
    for i in range(8):
        for bit in range(3):
            j = i ^ (1 << bit)
            if i < j:
                edges.append((i, j))
    return edges


# =============================================================================
# Hypercube embedding (n-qubit)
# =============================================================================


def hypercube_vertices_3d(n_qubits=6, scale=0.5):
    """
    Project 2^n vertices of an n-dimensional hypercube to 3D.

    Uses oblique projection with axes chosen to minimize visual overlap.

    Args:
        n_qubits: Number of qubits (dimensions).
        scale: Displacement scale per dimension.

    Returns:
        List of (x, y, z) positions for all 2^n vertices.
    """
    # Projection axes — spread around 3D to minimize overlap
    axes = [
        array([1.0, 0.0, 0.0]),
        array([0.7, 0.7, 0.0]),
        array([0.0, 1.0, 0.0]),
        array([-0.5, 0.7, 0.5]),
        array([-0.7, 0.0, 0.7]),
        array([-0.3, -0.5, 1.0]),
    ]

    n_states = 2**n_qubits
    positions = []
    for i in range(n_states):
        bits = format(i, f"0{n_qubits}b")
        pos = zeros(3)
        for bit_idx, bit in enumerate(bits):
            if bit == "1" and bit_idx < len(axes):
                pos += axes[bit_idx] * scale
        positions.append(tuple(pos))

    # Center at origin
    center = zeros(3)
    for p in positions:
        center += array(p)
    center /= n_states

    return [(p[0] - center[0], p[1] - center[1], p[2] - center[2]) for p in positions]


def hypercube_edges(n_qubits=6):
    """Generate edges of an n-dimensional hypercube (vertices differing by 1 bit)."""
    n_states = 2**n_qubits
    edges = []
    for i in range(n_states):
        for bit in range(n_qubits):
            j = i ^ (1 << bit)
            if i < j:
                edges.append((i, j))
    return edges


# =============================================================================
# Grover amplitude calculation
# =============================================================================


def grover_amplitudes(n_states, m_marked, valid_indices, k):
    """
    Compute amplitudes after k Grover iterations (closed-form).

    Args:
        n_states: Total number of states N.
        m_marked: Number of marked states M.
        valid_indices: Set of marked state indices.
        k: Number of Grover iterations.

    Returns:
        List of amplitudes for all states.
    """
    theta = arcsin(sqrt(m_marked / n_states))
    angle = (2 * k + 1) * theta

    amp_marked = sin(angle) / sqrt(m_marked)
    amp_unmarked = cos(angle) / sqrt(n_states - m_marked)

    return [amp_marked if i in valid_indices else amp_unmarked for i in range(n_states)]


def grover_amplitudes_mid_oracle(n_states, m_marked, valid_indices, k):
    """Amplitudes after k iterations + oracle (marked states negated)."""
    amps = grover_amplitudes(n_states, m_marked, valid_indices, k)
    return [-a if i in valid_indices else a for i, a in enumerate(amps)]


# =============================================================================
# Interference / Ripple embedding
# =============================================================================


def interference_sources(n_qubits, scale=1.0):
    """
    Generate 2D source positions for computational basis states.

    Arranges 2^n points on a circle of the given scale so each
    basis state |i⟩ has a spatial origin from which its "ripple"
    emanates. For small n the layout is a regular polygon; for
    n ≥ 4 it uses a double-ring.

    Args:
        n_qubits: Number of qubits.
        scale: Radius of the arrangement circle.

    Returns:
        Array of shape (2^n, 2) with (x, y) source positions.
    """
    n_states = 2**n_qubits
    positions = zeros((n_states, 2))

    if n_states <= 8:
        # Single ring
        for i in range(n_states):
            angle = 2 * pi * i / n_states
            positions[i] = [scale * cos(angle), scale * sin(angle)]
    else:
        # Double ring: first half on outer ring, second half on inner
        half = n_states // 2
        for i in range(half):
            angle = 2 * pi * i / half
            positions[i] = [scale * cos(angle), scale * sin(angle)]
        for i in range(half, n_states):
            angle = 2 * pi * (i - half) / (n_states - half)
            positions[i] = [0.5 * scale * cos(angle), 0.5 * scale * sin(angle)]

    return positions


def interference_heights(state, sources, grid_x, grid_y, wavelength=0.5, damping=0.3):
    """
    Compute interference pattern as a 2D height field.

    Each computational basis state |i⟩ emits a circular ripple from
    its source position. The amplitude and phase of state[i] set the
    ripple's strength and phase offset. Ripples interfere (superpose)
    at every grid point.

    This makes quantum interference *visible*: constructive interference
    creates peaks, destructive interference creates flat regions.

    The height at grid point (x, y) is::

        z(x, y) = Re( Σᵢ  aᵢ · exp(i·(2π·rᵢ/λ + φᵢ)) / (1 + damping·rᵢ) )

    where aᵢ = |state[i]|, φᵢ = arg(state[i]), rᵢ = distance to source i.

    Args:
        state: Complex state vector of length 2^n.
        sources: Array (2^n, 2) of source positions from interference_sources.
        grid_x: 1D array of x grid coordinates.
        grid_y: 1D array of y grid coordinates.
        wavelength: Spatial wavelength of the ripples.
        damping: Spatial damping factor (higher = faster decay).

    Returns:
        2D array (len(grid_y), len(grid_x)) of height values.
    """
    state = array(state, dtype=complex)
    amplitudes = np_abs(state)
    phases = np_angle(state)

    gx, gy = meshgrid(grid_x, grid_y)
    heights = zeros(gx.shape)

    k = 2 * pi / wavelength

    for i in range(len(state)):
        if amplitudes[i] < 1e-12:
            continue

        sx, sy = sources[i]
        r = sqrt((gx - sx) ** 2 + (gy - sy) ** 2)

        # Avoid division by zero at source
        r_safe = r + 1e-6

        # Ripple: amplitude × cos(kr + phase) / (1 + damping·r)
        wave = amplitudes[i] * cos(k * r_safe + phases[i]) / (1 + damping * r_safe)
        heights += wave

    return heights


def interference_heights_timed(state, sources, grid_x, grid_y, time, wavelength=0.5, damping=0.3, frequency=2.0):
    """
    Like interference_heights but with a time-dependent oscillation.

    Adds a ``-ω·t`` term to the phase of each ripple, creating
    animated expanding rings. Use this for the animated version.

    Args:
        state: Complex state vector.
        sources: Source positions array.
        grid_x: X grid coordinates.
        grid_y: Y grid coordinates.
        time: Current animation time.
        wavelength: Spatial wavelength.
        damping: Spatial damping factor.
        frequency: Temporal oscillation frequency (Hz).

    Returns:
        2D array of height values.
    """
    state = array(state, dtype=complex)
    amplitudes = np_abs(state)
    phases = np_angle(state)

    gx, gy = meshgrid(grid_x, grid_y)
    heights = zeros(gx.shape)

    k = 2 * pi / wavelength
    omega = 2 * pi * frequency

    for i in range(len(state)):
        if amplitudes[i] < 1e-12:
            continue

        sx, sy = sources[i]
        r = sqrt((gx - sx) ** 2 + (gy - sy) ** 2)
        r_safe = r + 1e-6

        wave = amplitudes[i] * cos(k * r_safe + phases[i] - omega * time) / (1 + damping * r_safe)
        heights += wave

    return heights


# =============================================================================
# Hopf fibration embedding
# =============================================================================

# The Hopf fibration maps S³ → S² (Bloch sphere) with U(1) fibers.
# A single-qubit state |ψ⟩ = α|0⟩ + β|1⟩ lives on S³ ⊂ C² ≅ R⁴.
# Writing α = a + bi, β = c + di gives the unit 3-sphere: a²+b²+c²+d²=1.
#
# The Hopf map π: S³ → S² sends (α,β) to the Bloch sphere point:
#   (2Re(α*β), 2Im(α*β), |α|²-|β|²)
#
# The fiber over a Bloch sphere point p is the circle of states
# e^{iφ}|ψ⟩ for φ ∈ [0, 2π) — all map to the same p.
#
# Stereographic projection S³ → R³ makes fibers visible as circles in R³:
#   (a,b,c,d) → (a/(1-d), b/(1-d), c/(1-d))  [projecting from south pole d=-1]
#
# Key fact: fibers over nearby points are LINKED circles (Hopf link).
# This is the topological content of phase — invisible on the Bloch sphere
# but visible as linking in the fibration.


def hopf_map(alpha, beta):
    """
    Hopf map: S³ → S² (Bloch sphere).

    Args:
        alpha: Complex amplitude of |0⟩.
        beta: Complex amplitude of |1⟩.

    Returns:
        Array [x, y, z] on the Bloch sphere.
    """
    x = 2.0 * (conj(alpha) * beta).real
    y = 2.0 * (conj(alpha) * beta).imag
    z = float(np_abs(alpha) ** 2 - np_abs(beta) ** 2)
    return array([x, y, z])


def stereographic_s3(alpha, beta):
    """
    Stereographic projection S³ → R³.

    Projects from the point (0, 0, 0, -1) on S³. States near the
    south pole of S³ project to large coordinates (handled by clamping).

    Args:
        alpha: Complex amplitude of |0⟩.
        beta: Complex amplitude of |1⟩.

    Returns:
        Array [x, y, z] in R³.
    """
    a = alpha.real
    b = alpha.imag
    c = beta.real
    d = beta.imag

    denom = 1.0 - d
    if abs(denom) < 1e-8:
        # Near the projection pole — clamp to large but finite
        denom = 1e-8 if denom >= 0 else -1e-8

    return array([a / denom, b / denom, c / denom])


def hopf_fiber(alpha, beta, n_points=64):
    """
    Compute the Hopf fiber circle for a state (α, β).

    The fiber is the set of states ``e^{iφ} (α, β)`` for φ ∈ [0, 2π).
    These all map to the same Bloch sphere point but trace a circle
    in S³, which projects to a circle in R³ via stereographic projection.

    Args:
        alpha: Complex amplitude of |0⟩.
        beta: Complex amplitude of |1⟩.
        n_points: Number of points around the fiber circle.

    Returns:
        Array of shape (n_points, 3) — the fiber circle in R³.
    """
    phis = np_linspace(0, 2 * pi, n_points, endpoint=True)
    points = zeros((n_points, 3))

    for i, phi in enumerate(phis):
        phase = np_exp(1j * phi)
        a_rot = phase * alpha
        b_rot = phase * beta
        points[i] = stereographic_s3(a_rot, b_rot)

    return points


def hopf_fiber_from_bloch(theta, phi_bloch, n_points=64):
    """
    Compute a Hopf fiber from Bloch sphere angles.

    Converts (θ, φ) on the Bloch sphere to a canonical state
    |ψ⟩ = cos(θ/2)|0⟩ + e^{iφ}sin(θ/2)|1⟩ and computes its fiber.

    Args:
        theta: Polar angle on Bloch sphere [0, π].
        phi_bloch: Azimuthal angle on Bloch sphere [0, 2π).
        n_points: Number of points around the fiber circle.

    Returns:
        Array of shape (n_points, 3) — the fiber circle in R³.
    """
    alpha = complex(cos(theta / 2), 0)
    beta = np_exp(1j * phi_bloch) * sin(theta / 2)
    return hopf_fiber(alpha, beta, n_points)


def hopf_fibers_along_path(bloch_thetas, bloch_phis, n_fiber_points=64):
    """
    Compute Hopf fibers for a sequence of Bloch sphere points.

    Useful for visualizing how fibers change as the state evolves
    under a gate sequence.

    Args:
        bloch_thetas: Array of polar angles on Bloch sphere.
        bloch_phis: Array of azimuthal angles on Bloch sphere.
        n_fiber_points: Points per fiber circle.

    Returns:
        List of arrays, each of shape (n_fiber_points, 3).
    """
    fibers = []
    for theta, phi_b in zip(bloch_thetas, bloch_phis, strict=True):
        fibers.append(hopf_fiber_from_bloch(theta, phi_b, n_fiber_points))
    return fibers


def bloch_angles(alpha, beta):
    """
    Extract Bloch sphere angles (θ, φ) from state amplitudes.

    Args:
        alpha: Complex amplitude of |0⟩.
        beta: Complex amplitude of |1⟩.

    Returns:
        Tuple (theta, phi) where theta ∈ [0, π], phi ∈ [-π, π].
    """
    theta = 2.0 * arccos(min(float(np_abs(alpha)), 1.0))

    if np_abs(beta) < 1e-12:
        phi_val = 0.0
    else:
        # Remove global phase: make alpha real and positive
        if np_abs(alpha) > 1e-12:
            beta_adjusted = beta / alpha * np_abs(alpha)
        else:
            beta_adjusted = beta
        phi_val = float(np_angle(beta_adjusted))

    return theta, phi_val
