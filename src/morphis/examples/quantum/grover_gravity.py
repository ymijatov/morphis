"""
Grover's Algorithm — Gravity Well Visualization

Maps quantum search to a physical landscape where the marked state
is a valley and the algorithm is gravity pulling probability downhill.

The terrain is a 2D surface where each basis state has a position.
The oracle "digs" a depression at the marked state, and diffusion
causes the probability cloud to flow into the valley. After enough
iterations the cloud is concentrated in the well — the state has
been "found" by rolling downhill.

This is intuitive because everyone understands balls rolling into
valleys. The key quantum insight: unlike a classical ball that would
just sit wherever you put it, the quantum probability cloud spreads
across the entire landscape and concentrates *collectively* through
interference (see grover_interference for the wave picture).

Three animated phases:
  Phase 0: Flat landscape, uniform probability cloud
  Phase 1: Oracle digs the well (terrain deforms)
  Phase 2: Diffusion — probability flows into the valley

Probability is shown as glowing spheres sitting on the terrain surface,
with radius proportional to sqrt(probability) and vertical position
tracking the terrain height beneath them.

Run:
  uv run python -m morphis.examples.quantum.grover_gravity
  uv run python -m morphis.examples.quantum.grover_gravity --qubits 3
"""

import argparse

from numpy import (
    array,
    exp,
    linspace,
    sqrt,
    zeros,
)

from morphis.quantum import (
    Choreography,
    create_heightfield,
    create_sphere,
    grover_amplitudes,
    grover_amplitudes_mid_oracle,
    update_heightfield,
    update_sphere,
)
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60

DURATION_FADE_IN = 1.5
DURATION_INITIAL = 2.0
DURATION_ORACLE = 4.0
DURATION_PAUSE = 1.5
DURATION_DIFFUSION = 4.0
DURATION_HOLD = 5.0

# Terrain
NX, NY = 60, 60
GRID_EXTENT = 2.0
WELL_DEPTH = 0.8  # Maximum depth of the gravity well
WELL_SIGMA = 0.5  # Gaussian width of the well

# Probability spheres
RADIUS_BASE = 0.03
RADIUS_SCALE = 0.25

# Colors
COLOR_TERRAIN = (0.35, 0.45, 0.55)  # Stone grey-blue
COLOR_TERRAIN_WELL = (0.15, 0.25, 0.45)  # Darker in the well
COLOR_VALID = (0.2, 0.85, 0.4)  # Bright green for marked state
COLOR_INVALID = (0.6, 0.55, 0.5)  # Muted stone for others
COLOR_GRID = (0.3, 0.35, 0.4)  # Subtle grid lines


# =============================================================================
# Terrain generation
# =============================================================================


def state_positions_2d(n_qubits, scale=1.0):
    """
    Lay out 2^n states on a 2D grid.

    For 2 qubits: 2×2 grid. For 3 qubits: 2×4 or 3×3-ish.
    For 4+: rectangular grid closest to square.

    Returns:
        Array of shape (2^n, 2) with (x, y) positions.
    """
    n_states = 2**n_qubits
    # Find grid dimensions closest to square
    cols = int(sqrt(n_states) + 0.5)
    rows = (n_states + cols - 1) // cols

    positions = zeros((n_states, 2))
    for i in range(n_states):
        row = i // cols
        col = i % cols
        x = (col - (cols - 1) / 2) * scale
        y = (row - (rows - 1) / 2) * scale
        positions[i] = [x, y]

    return positions


def gaussian_well(grid_x, grid_y, center, depth, sigma):
    """
    Create a Gaussian depression in the terrain.

    Returns 2D array of negative height values (well = negative).
    """
    from numpy import meshgrid

    gx, gy = meshgrid(grid_x, grid_y)
    r2 = (gx - center[0]) ** 2 + (gy - center[1]) ** 2
    return -depth * exp(-r2 / (2 * sigma**2))


# =============================================================================
# Scene Construction
# =============================================================================


def create_scene(n_qubits=2, marked_index=None):
    """
    Visualize Grover's algorithm as probability flowing into a gravity well.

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

    # State positions on a grid
    spacing = 1.2 if n_qubits <= 2 else 0.8
    positions = state_positions_2d(n_qubits, scale=spacing)

    # Grid for the height field
    grid_x = linspace(-GRID_EXTENT, GRID_EXTENT, NX)
    grid_y = linspace(-GRID_EXTENT, GRID_EXTENT, NY)

    # Well center = position of marked state
    well_center = positions[marked_index]

    # Console output
    print()
    print("Grover's Algorithm — Gravity Well Visualization")
    print("=" * 50)
    print(f"  Qubits:        {n_qubits}")
    print(f"  Total states:  {n_states}")
    print(f"  Marked state:  |{marked_index:0{n_qubits}b}⟩ (index {marked_index})")
    print(f"  Well center:   ({well_center[0]:.2f}, {well_center[1]:.2f})")
    print()
    print("  The terrain is flat → oracle digs a well → probability flows in.")
    print("  Sphere radius ∝ √P(state). Everyone rolls downhill.")
    print()

    # Amplitude snapshots
    amps_uniform = array([1.0 / sqrt(n_states)] * n_states)
    amps_after_oracle = array(grover_amplitudes_mid_oracle(n_states, 1, marked_set, 0))
    amps_after_diffusion = array(grover_amplitudes(n_states, 1, marked_set, 1))

    p_before = amps_uniform[marked_index] ** 2
    p_after = amps_after_diffusion[marked_index] ** 2
    print(f"  P(marked) before: {p_before * 100:.1f}%")
    print(f"  P(marked) after:  {p_after * 100:.1f}%")
    print(f"  Amplification:    {p_after / p_before:.1f}×")
    print()

    # =========================================================================
    # Create visual elements
    # =========================================================================

    # Terrain (starts flat)
    flat_heights = zeros((NY, NX))
    terrain = create_heightfield(
        (-GRID_EXTENT, GRID_EXTENT),
        (-GRID_EXTENT, GRID_EXTENT),
        nx=NX,
        ny=NY,
        heights=flat_heights,
    )

    # Full well terrain (precomputed for interpolation target)
    well_heights = gaussian_well(grid_x, grid_y, well_center, WELL_DEPTH, WELL_SIGMA)

    # Probability spheres — sitting on the terrain
    initial_prob = 1.0 / n_states
    initial_radius = RADIUS_BASE + sqrt(initial_prob) * RADIUS_SCALE
    spheres = []
    for i in range(n_states):
        px, py = positions[i]
        s = create_sphere((px, py, 0.0), initial_radius)
        spheres.append(s)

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
        terrain,
        color=COLOR_TERRAIN,
        opacity=0.7,
        smooth_shading=True,
        show_edges=False,
    )

    for i, s in enumerate(spheres):
        color = COLOR_VALID if i == marked_index else COLOR_INVALID
        opacity = 0.9 if i == marked_index else 0.6
        scene.add(s, color=color, opacity=opacity)

    scene.add_light(position=(0, 0, 8), intensity=0.7, directional=True)
    scene.add_light(position=(5, -5, 4), intensity=0.5, directional=True)
    scene.add_light(position=(-3, 3, 2), intensity=0.3, directional=True)

    scene.camera(
        position=(0.0, -5.0, 4.0),
        focal_point=(0, 0, -0.2),
    )

    # =========================================================================
    # Animation
    # =========================================================================

    ch = Choreography(scene, frame_rate=FRAME_RATE)

    def terrain_height_at(x, y, heights_2d):
        """Sample terrain height at a point via nearest-grid lookup."""
        ix = int((x - grid_x[0]) / (grid_x[-1] - grid_x[0]) * (NX - 1))
        iy = int((y - grid_y[0]) / (grid_y[-1] - grid_y[0]) * (NY - 1))
        ix = max(0, min(NX - 1, ix))
        iy = max(0, min(NY - 1, iy))
        return float(heights_2d[iy, ix])

    def update_spheres_on_terrain(amps, current_heights):
        """Update sphere positions and radii based on amplitudes and terrain."""
        for i in range(n_states):
            prob = amps[i] ** 2
            radius = RADIUS_BASE + sqrt(prob) * RADIUS_SCALE
            px, py = positions[i]
            pz = terrain_height_at(px, py, current_heights) + radius
            update_sphere(spheres[i], (px, py, pz), radius)

    # Phase 0: Fade in + initial hold
    print("  Phase 0: Flat landscape, uniform probability")
    ch.fade_in(DURATION_FADE_IN)

    n_initial = int(DURATION_INITIAL * FRAME_RATE)
    for _ in range(n_initial):
        update_spheres_on_terrain(amps_uniform, flat_heights)
        scene.capture(ch.t)
        ch._t += ch._dt

    # Phase 1: Oracle — dig the well
    print("  Phase 1: Oracle digs the gravity well")
    n_oracle = int(DURATION_ORACLE * FRAME_RATE)
    for frame in range(n_oracle):
        progress = ease_in_out_cubic((frame + 1) / n_oracle)

        # Interpolate terrain
        current_heights = flat_heights + progress * (well_heights - flat_heights)
        update_heightfield(terrain, current_heights, NX, NY)

        # Interpolate amplitudes
        current_amps = amps_uniform + progress * (amps_after_oracle - amps_uniform)
        update_spheres_on_terrain(current_amps, current_heights)

        scene.capture(ch.t)
        ch._t += ch._dt

    # Pause
    n_pause = int(DURATION_PAUSE * FRAME_RATE)
    for _ in range(n_pause):
        update_spheres_on_terrain(amps_after_oracle, well_heights)
        scene.capture(ch.t)
        ch._t += ch._dt

    # Phase 2: Diffusion — probability flows into the well
    print("  Phase 2: Probability flows into the valley")
    n_diffusion = int(DURATION_DIFFUSION * FRAME_RATE)
    for frame in range(n_diffusion):
        progress = ease_in_out_cubic((frame + 1) / n_diffusion)

        current_amps = amps_after_oracle + progress * (amps_after_diffusion - amps_after_oracle)
        update_spheres_on_terrain(current_amps, well_heights)

        scene.capture(ch.t)
        ch._t += ch._dt

    # Hold final
    print("  Final: probability concentrated in the well")
    n_hold = int(DURATION_HOLD * FRAME_RATE)
    for _ in range(n_hold):
        update_spheres_on_terrain(amps_after_diffusion, well_heights)
        scene.capture(ch.t)
        ch._t += ch._dt

    print()
    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the gravity well Grover visualization."""
    parser = argparse.ArgumentParser(
        description="Grover's Algorithm — Gravity Well Visualization",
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
