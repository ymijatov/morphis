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

from numpy import arcsin, pi, sqrt

from morphis.quantum import (
    create_edge_mesh,
    create_sphere,
    grover_amplitudes,
    grover_amplitudes_mid_oracle,
    hypercube_edges,
    hypercube_vertices_3d,
    update_sphere,
)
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

    spheres = []
    for i in range(n_states):
        radius = RADIUS_BASE + abs(initial_amp) * RADIUS_SCALE
        s = create_sphere(positions[i], radius, n_phi=8, n_theta=6)
        spheres.append(s)

    edge_mesh = create_edge_mesh(positions, edges, width=0.003)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=SMALL_SQUARE,
        show_basis=False,
    )

    scene.add(edge_mesh, color=COLOR_EDGES, opacity=0.15)

    for i, s in enumerate(spheres):
        color = COLOR_VALID if i in valid_set else COLOR_INVALID
        opacity = 0.9 if i in valid_set else 0.4
        scene.add(s, color=color, opacity=opacity)

    scene.add_light(position=(5, -3, 5), intensity=0.8, directional=True)
    scene.add_light(position=(-3, 5, 2), intensity=0.3, directional=True)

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
            update_sphere(spheres[i], positions[i], radius, n_phi=8, n_theta=6)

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
            update_sphere(spheres[i], positions[i], radius, n_phi=8, n_theta=6)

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
