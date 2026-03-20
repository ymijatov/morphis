"""
Quantum circuit simulation utilities for visualizations.

Provides standard gate matrices, eigendecomposition-based trajectory
interpolation, and SVD plane fitting for gate disc orientation.
"""

from numpy import (
    array,
    diag,
    eye,
    kron,
    linspace,
    sqrt,
)
from numpy.linalg import eig, inv, svd


# =============================================================================
# Standard single-qubit gates
# =============================================================================

I2 = eye(2, dtype=complex)
"""2×2 identity gate."""

H = array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)
"""Hadamard gate."""

X = array([[0, 1], [1, 0]], dtype=complex)
"""Pauli-X gate."""

Z = array([[1, 0], [0, -1]], dtype=complex)
"""Pauli-Z gate."""

# Projectors for building controlled gates
P0 = array([[1, 0], [0, 0]], dtype=complex)
"""|0><0| projector."""

P1 = array([[0, 0], [0, 1]], dtype=complex)
"""|1><1| projector."""


# =============================================================================
# Multi-qubit gate builders
# =============================================================================


def tensor(*gates):
    """
    Tensor (Kronecker) product of gate matrices.

    Example: tensor(H, I2) gives H ⊗ I.
    """
    result = gates[0]
    for g in gates[1:]:
        result = kron(result, g)
    return result


def controlled(control_pos, target_pos, gate, n_qubits):
    """
    Build a controlled gate for an n-qubit system.

    Args:
        control_pos: Control qubit index (0-indexed from left).
        target_pos: Target qubit index.
        gate: 2×2 unitary to apply when control is |1>.
        n_qubits: Total number of qubits.

    Returns:
        2^n × 2^n unitary matrix.
    """
    dim = 2**n_qubits
    result = eye(dim, dtype=complex)

    for i in range(dim):
        ctrl_bit = (i >> (n_qubits - 1 - control_pos)) & 1
        if ctrl_bit == 1:
            tgt_bit = (i >> (n_qubits - 1 - target_pos)) & 1
            j = i ^ (1 << (n_qubits - 1 - target_pos))
            if tgt_bit == 0:
                result[i, i] = gate[0, 0]
                result[i, j] = gate[0, 1]
            else:
                result[i, i] = gate[1, 1]
                result[i, j] = gate[1, 0]

    return result


# =============================================================================
# Trajectory computation
# =============================================================================


def compute_trajectory(state, gate, embedding_fn, n_points=64):
    """
    Compute a smooth trajectory through an embedding during gate application.

    Uses eigendecomposition: U = V D V⁻¹
    Intermediate: |ψ(t)⟩ = V D^t V⁻¹ |ψ(0)⟩ for t ∈ [0, 1]

    Args:
        state: Initial state vector.
        gate: Unitary gate matrix.
        embedding_fn: Function mapping state vector → 3D coordinates.
        n_points: Number of interpolation points.

    Returns:
        Array of shape (n_points, 3) with embedded coordinates.
    """
    eigenvalues, V = eig(gate)
    V_inv = inv(V)

    coords_in_V = V_inv @ state
    points = []

    for t in linspace(0, 1, n_points):
        Dt = diag(eigenvalues**t)
        state_t = V @ Dt @ coords_in_V
        points.append(embedding_fn(state_t))

    return array(points)


def compute_trajectory_with_metric(state, gate, embedding_fn, metric_fn, n_points=64):
    """
    Like compute_trajectory but also evaluates a metric at each point.

    Args:
        state: Initial state vector.
        gate: Unitary gate matrix.
        embedding_fn: Function mapping state → 3D coordinates.
        metric_fn: Function mapping state → scalar (e.g. linear entropy).
        n_points: Number of interpolation points.

    Returns:
        Tuple of (points array, metric values list).
    """
    eigenvalues, V = eig(gate)
    V_inv = inv(V)

    coords_in_V = V_inv @ state
    points = []
    metrics = []

    for t in linspace(0, 1, n_points):
        Dt = diag(eigenvalues**t)
        state_t = V @ Dt @ coords_in_V
        points.append(embedding_fn(state_t))
        metrics.append(metric_fn(state_t))

    return array(points), metrics


# =============================================================================
# Plane fitting
# =============================================================================


def fit_gate_plane(trajectory):
    """
    Fit a plane to trajectory points via SVD.

    Used to orient gate indicator discs perpendicular to the
    trajectory's dominant plane.

    Args:
        trajectory: Array of shape (N, 3).

    Returns:
        Tuple of (center, normal, is_entangling).
        is_entangling is True if trajectory spans 2+ axes.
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

    # Heuristic: if trajectory spans multiple axes, it's entangling
    span = trajectory.max(axis=0) - trajectory.min(axis=0)
    n_moving = sum(1 for s_val in span if s_val > 0.01)
    is_entangling = n_moving >= 2

    return center, normal, is_entangling
