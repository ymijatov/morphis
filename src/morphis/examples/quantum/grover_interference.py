"""
Grover's Algorithm — Interference Ripple Visualization

Visualizes quantum interference as physical wave superposition on a 2D
surface. Each computational basis state emits a circular ripple from a
source position. The ripples interfere — constructively at the marked
state, destructively everywhere else.

This is perhaps the most intuitive quantum visualization: people
understand water waves. When Grover's oracle phase-flips the marked
state, its ripple inverts. The subsequent diffusion step creates a
pattern where all ripples reinforce at the target — the amplitude
literally rises as a peak.

Three animated phases:
  Phase 0: Uniform superposition — all sources ripple equally.
           The surface is a flat, uniform interference pattern.
  Phase 1: Oracle — the marked state's ripple inverts (phase flip).
           A visible disturbance propagates from the marked source.
  Phase 2: Diffusion — amplitudes redistribute. Constructive
           interference builds a clear peak at the marked state.

The height at each grid point is:

    z(x,y) = Re( Σᵢ aᵢ · cos(k·rᵢ + φᵢ - ωt) / (1 + d·rᵢ) )

where aᵢ = |amplitude of state i|, φᵢ = phase, rᵢ = distance to
source i, k = wavenumber, ω = temporal frequency, d = damping.

Run:
  uv run python -m morphis.examples.quantum.grover_interference
  uv run python -m morphis.examples.quantum.grover_interference --qubits 3
"""

import argparse

from numpy import array, linspace, sqrt

from morphis.quantum import (
    Choreography,
    create_heightfield,
    grover_amplitudes,
    grover_amplitudes_mid_oracle,
    interference_heights_timed,
    interference_sources,
    update_heightfield,
)
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60

DURATION_FADE_IN = 1.5
DURATION_INITIAL = 3.0  # Show uniform superposition
DURATION_ORACLE = 4.0  # Oracle phase flip
DURATION_PAUSE = 1.5  # Pause between oracle & diffusion
DURATION_DIFFUSION = 4.0  # Diffusion (amplitude amplification)
DURATION_HOLD = 5.0  # Hold final state

# Grid
NX, NY = 80, 80
GRID_EXTENT = 2.5  # Half-width of the surface

# Wave physics
WAVELENGTH = 0.5
DAMPING = 0.3
FREQUENCY = 2.0  # Temporal oscillation (Hz)
HEIGHT_SCALE = 0.6  # Visual amplification of wave height

# Colors
COLOR_SURFACE = (0.2, 0.5, 0.85)  # Water blue
COLOR_SURFACE_PEAK = (0.95, 0.85, 0.2)  # Gold for peaks
COLOR_SOURCES = (0.75, 0.6, 0.85)  # Soft lavender for unmarked sources
COLOR_MARKED = (0.95, 0.3, 0.2)  # Red for marked state source


# =============================================================================
# Scene Construction
# =============================================================================


def create_scene(n_qubits=2, marked_index=None):
    """
    Visualize Grover's algorithm as interfering ripples on a surface.

    Args:
        n_qubits: Number of qubits (2-4 recommended).
        marked_index: Index of the marked state. Default: last state.

    Returns:
        Configured Scene ready for show().
    """
    n_states = 2**n_qubits
    if marked_index is None:
        marked_index = n_states - 1
    marked_set = {marked_index}

    # Source positions on a circle
    sources = interference_sources(n_qubits, scale=1.2)

    # Grid for the height field
    grid_x = linspace(-GRID_EXTENT, GRID_EXTENT, NX)
    grid_y = linspace(-GRID_EXTENT, GRID_EXTENT, NY)

    # Console output
    print()
    print("Grover's Algorithm — Interference Ripple Visualization")
    print("=" * 55)
    print(f"  Qubits:        {n_qubits}")
    print(f"  Total states:  {n_states}")
    print(f"  Marked state:  |{marked_index:0{n_qubits}b}⟩ (index {marked_index})")
    print(f"  Source at:     ({sources[marked_index][0]:.2f}, {sources[marked_index][1]:.2f})")
    print()
    print("  Each basis state emits a circular ripple.")
    print("  Oracle inverts the marked state's ripple.")
    print("  Diffusion makes ripples constructively interfere at the target.")
    print()

    # Amplitude snapshots
    amps_uniform = array([1.0 / sqrt(n_states)] * n_states)
    amps_after_oracle = array(grover_amplitudes_mid_oracle(n_states, 1, marked_set, 0))
    amps_after_diffusion = array(grover_amplitudes(n_states, 1, marked_set, 1))

    # Report
    p_marked_before = amps_uniform[marked_index] ** 2
    p_marked_after = amps_after_diffusion[marked_index] ** 2
    print(f"  P(marked) before: {p_marked_before * 100:.1f}%")
    print(f"  P(marked) after:  {p_marked_after * 100:.1f}%")
    print(f"  Amplification:    {p_marked_after / p_marked_before:.1f}×")
    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    # Initial height field (flat)
    surface = create_heightfield(
        (-GRID_EXTENT, GRID_EXTENT),
        (-GRID_EXTENT, GRID_EXTENT),
        nx=NX,
        ny=NY,
    )

    # Source marker spheres
    from morphis.quantum import create_sphere

    source_spheres = []
    for i in range(n_states):
        sx, sy = sources[i]
        radius = 0.07 if i == marked_index else 0.045
        s = create_sphere((sx, sy, 0.0), radius)
        source_spheres.append(s)

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=LARGE_SQUARE,
        show_basis=False,
    )

    scene.add(
        surface,
        color=COLOR_SURFACE,
        opacity=0.85,
        smooth_shading=True,
        show_edges=False,
    )

    for i, s in enumerate(source_spheres):
        color = COLOR_MARKED if i == marked_index else COLOR_SOURCES
        opacity = 0.95 if i == marked_index else 0.75
        scene.add(s, color=color, opacity=opacity)

    scene.add_light(position=(0, 0, 8), intensity=0.8, directional=True)
    scene.add_light(position=(5, -5, 4), intensity=0.4, directional=True)

    scene.camera(
        position=(1.5, -6.0, 5.5),
        focal_point=(0, 0, 0),
    )

    # =========================================================================
    # Animation helper
    # =========================================================================

    ch = Choreography(scene, frame_rate=FRAME_RATE)

    def update_surface_from_state(state_amps, time_offset=0.0):
        """Compute interference pattern and update the heightfield."""
        # Build a complex state vector from real amplitudes
        # (Grover amplitudes are real, but the ripple uses complex phases)
        state_complex = array(state_amps, dtype=complex)

        heights = interference_heights_timed(
            state_complex,
            sources,
            grid_x,
            grid_y,
            time=ch.t + time_offset,
            wavelength=WAVELENGTH,
            damping=DAMPING,
            frequency=FREQUENCY,
        )
        update_heightfield(surface, heights * HEIGHT_SCALE, NX, NY)

    # =========================================================================
    # Phase 0: Fade in + uniform superposition
    # =========================================================================

    print("  Phase 0: Uniform superposition — all ripples equal")
    ch.fade_in(DURATION_FADE_IN)

    # Animate the uniform state with time-dependent ripples
    n_initial = int(DURATION_INITIAL * FRAME_RATE)
    for _ in range(n_initial):
        update_surface_from_state(amps_uniform)
        scene.capture(ch.t)
        ch._t += ch._dt

    # =========================================================================
    # Phase 1: Oracle — marked state amplitude inverts
    # =========================================================================

    print("  Phase 1: Oracle — marked state ripple inverts")
    n_oracle = int(DURATION_ORACLE * FRAME_RATE)
    for frame in range(n_oracle):
        progress = frame / n_oracle
        # Smoothly interpolate amplitudes
        current_amps = amps_uniform + progress * (amps_after_oracle - amps_uniform)
        update_surface_from_state(current_amps)
        scene.capture(ch.t)
        ch._t += ch._dt

    # Pause
    n_pause = int(DURATION_PAUSE * FRAME_RATE)
    for _ in range(n_pause):
        update_surface_from_state(amps_after_oracle)
        scene.capture(ch.t)
        ch._t += ch._dt

    # =========================================================================
    # Phase 2: Diffusion — constructive interference at marked state
    # =========================================================================

    print("  Phase 2: Diffusion — constructive interference builds peak")
    n_diffusion = int(DURATION_DIFFUSION * FRAME_RATE)
    for frame in range(n_diffusion):
        progress = frame / n_diffusion
        current_amps = amps_after_oracle + progress * (amps_after_diffusion - amps_after_oracle)
        update_surface_from_state(current_amps)
        scene.capture(ch.t)
        ch._t += ch._dt

    # =========================================================================
    # Hold final state
    # =========================================================================

    print("  Final: holding amplified state")
    n_hold = int(DURATION_HOLD * FRAME_RATE)
    for _ in range(n_hold):
        update_surface_from_state(amps_after_diffusion)
        scene.capture(ch.t)
        ch._t += ch._dt

    print()
    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the interference ripple Grover visualization."""
    parser = argparse.ArgumentParser(
        description="Grover's Algorithm — Interference Ripple Visualization",
    )
    parser.add_argument(
        "--qubits",
        "-q",
        type=int,
        default=2,
        help="Number of qubits (default: 2)",
    )
    parser.add_argument(
        "--marked",
        "-m",
        type=int,
        default=None,
        help="Index of the marked state (default: last state)",
    )
    args = parser.parse_args()

    scene = create_scene(n_qubits=args.qubits, marked_index=args.marked)

    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
