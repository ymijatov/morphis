"""
Measurement as Shadow — Projection Visualization

A quantum state is a 3D object. Measurement is shining a light on it
from a particular direction and looking at the shadow. Different
measurement bases = different light directions = different shadows
from the same object.

This makes measurement intuitive: you're not "collapsing" anything
mysterious — you're looking at a 3D object from one angle and seeing
a 2D projection. The "weirdness" is just that different angles give
genuinely different views, and you can only look from one angle at a time.

For a single qubit:
  - The quantum state is the Bloch vector (3D arrow inside a sphere)
  - Measurement in the Z basis (|0⟩/|1⟩) = light along Z axis
    → shadow on XY plane → P(|0⟩) = (1+z)/2, P(|1⟩) = (1-z)/2
  - Measurement in the X basis (|+⟩/|−⟩) = light along X axis
    → shadow on YZ plane → P(|+⟩) = (1+x)/2, P(|−⟩) = (1-x)/2
  - Measurement in the Y basis (|i⟩/|−i⟩) = light along Y axis
    → shadow on XZ plane → P(|i⟩) = (1+y)/2, P(|−i⟩) = (1-y)/2

The animation cycles through measurement bases, rotating the "light"
and showing how the shadow (probability distribution) changes while
the state itself stays fixed.

Two modes:
  --rotate (default)  Smoothly rotate measurement basis around the
                      state, showing the shadow continuously changing.
  --bases             Show Z, X, Y measurements side by side with
                      bar charts for each probability distribution.

Run:
  uv run python -m morphis.examples.quantum.measurement_shadow
  uv run python -m morphis.examples.quantum.measurement_shadow --bases
"""

import argparse

from numpy import (
    array,
    cos,
    pi,
    sin,
    sqrt,
)

from morphis.quantum import (
    Choreography,
    create_sphere,
    create_trail_mesh,
    update_sphere,
)
from morphis.utils.easing import ease_in_out_cubic
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60

DURATION_FADE_IN = 2.0
DURATION_ROTATION = 12.0  # Full rotation cycle
DURATION_PER_BASIS = 3.0  # Time per basis in --bases mode
DURATION_HOLD = 4.0
DURATION_TRANSITION = 2.0

# Bloch sphere
BLOCH_RADIUS = 1.0

# Shadow projection
SHADOW_FLOOR_Z = -1.8  # Z position of the shadow floor
SHADOW_WALL_X = -1.8  # X position of the shadow wall (YZ plane)
SHADOW_WALL_Y = 1.8  # Y position of the shadow wall (XZ plane)
BAR_WIDTH = 0.08
BAR_MAX_HEIGHT = 0.8

# Colors
COLOR_BLOCH_WIRE = (0.5, 0.5, 0.55)  # Steel grey wireframe
COLOR_STATE = (0.95, 0.85, 0.2)  # Gold state vector
COLOR_SHADOW_Z = (0.3, 0.7, 0.4)  # Green — Z basis shadow
COLOR_SHADOW_X = (0.9, 0.4, 0.3)  # Red — X basis shadow
COLOR_SHADOW_Y = (0.3, 0.5, 0.9)  # Blue — Y basis shadow
COLOR_LIGHT = (1.0, 0.95, 0.7)  # Warm light indicator
COLOR_FLOOR = (0.25, 0.28, 0.32)  # Dark floor
COLOR_BAR_0 = (0.3, 0.75, 0.4)  # Bar for |0⟩/|+⟩/|i⟩
COLOR_BAR_1 = (0.85, 0.35, 0.3)  # Bar for |1⟩/|−⟩/|−i⟩


# =============================================================================
# Bloch vector utilities
# =============================================================================


def bloch_vector(theta, phi):
    """State |ψ⟩ = cos(θ/2)|0⟩ + e^{iφ}sin(θ/2)|1⟩ → Bloch vector."""
    return array([
        sin(theta) * cos(phi),
        sin(theta) * sin(phi),
        cos(theta),
    ])


def probabilities_in_basis(bloch_vec, basis_axis):
    """
    Compute measurement probabilities in the given basis.

    P(+) = (1 + v·â)/2, P(−) = (1 − v·â)/2
    where â is the measurement axis unit vector.

    Returns (P_plus, P_minus).
    """
    dot = float(bloch_vec @ basis_axis)
    return (1 + dot) / 2, (1 - dot) / 2


def project_shadow(bloch_vec, basis_axis, scale=BLOCH_RADIUS):
    """
    Project the Bloch vector onto the plane perpendicular to basis_axis.

    Returns the 3D position of the shadow point.
    """
    dot = float(bloch_vec @ basis_axis)
    shadow = bloch_vec - dot * basis_axis
    return shadow * scale


# =============================================================================
# Bloch sphere wireframe
# =============================================================================


def create_bloch_wireframe(radius=BLOCH_RADIUS, n_points=64):
    """Create great circle trails for the Bloch sphere."""
    trails = []
    for axis_fn in [
        lambda a: [radius * cos(a), radius * sin(a), 0.0],  # XY
        lambda a: [radius * cos(a), 0.0, radius * sin(a)],  # XZ
        lambda a: [0.0, radius * cos(a), radius * sin(a)],  # YZ
    ]:
        pts = [axis_fn(2 * pi * i / n_points) for i in range(n_points + 1)]
        trails.append(array(pts))
    return trails


# =============================================================================
# Scene — Rotating measurement basis
# =============================================================================


def create_rotate_scene():
    """
    Continuously rotate the measurement basis around a fixed state.

    The state is |ψ⟩ with θ=π/3, φ=π/4 (tilted, interesting in all bases).
    The shadow of the Bloch vector is projected onto a floor plane below,
    and the "light direction" (measurement axis) rotates smoothly.

    As the light rotates:
    - When aligned with the state: one shadow point collapses to the axis
    - When perpendicular: shadow is largest (most uncertainty)
    - The shadow shrinks and grows, showing how the same state gives
      different certainties in different measurement bases.
    """
    # State: θ=π/3 (60°), φ=π/4 (45°) — not aligned with any standard axis
    theta_state = pi / 3
    phi_state = pi / 4
    bv = bloch_vector(theta_state, phi_state) * BLOCH_RADIUS

    print()
    print("Measurement as Shadow — Rotating Basis")
    print("=" * 42)
    print()
    print(f"  State: θ={theta_state / pi:.2f}π, φ={phi_state / pi:.2f}π")
    print(f"  Bloch vector: ({bv[0]:.3f}, {bv[1]:.3f}, {bv[2]:.3f})")
    print()
    print("  Z-basis (|0⟩/|1⟩):")
    pz0, pz1 = probabilities_in_basis(bv / BLOCH_RADIUS, array([0, 0, 1.0]))
    print(f"    P(|0⟩) = {pz0:.3f}, P(|1⟩) = {pz1:.3f}")
    print("  X-basis (|+⟩/|−⟩):")
    px0, px1 = probabilities_in_basis(bv / BLOCH_RADIUS, array([1.0, 0, 0]))
    print(f"    P(|+⟩) = {px0:.3f}, P(|−⟩) = {px1:.3f}")
    print("  Y-basis (|i⟩/|−i⟩):")
    py0, py1 = probabilities_in_basis(bv / BLOCH_RADIUS, array([0, 1.0, 0]))
    print(f"    P(|i⟩) = {py0:.3f}, P(|−i⟩) = {py1:.3f}")
    print()

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=LARGE_SQUARE,
        show_basis=False,
    )

    # Bloch sphere wireframe
    for circ in create_bloch_wireframe():
        trail = create_trail_mesh(circ, width=0.005)
        scene.add(trail, color=COLOR_BLOCH_WIRE, opacity=0.2)

    # Axis markers (small spheres at poles)
    axis_markers = [
        ((0, 0, BLOCH_RADIUS + 0.06), COLOR_SHADOW_Z, "|0⟩"),
        ((0, 0, -BLOCH_RADIUS - 0.06), COLOR_SHADOW_Z, "|1⟩"),
        ((BLOCH_RADIUS + 0.06, 0, 0), COLOR_SHADOW_X, "|+⟩"),
        ((-BLOCH_RADIUS - 0.06, 0, 0), COLOR_SHADOW_X, "|−⟩"),
        ((0, BLOCH_RADIUS + 0.06, 0), COLOR_SHADOW_Y, "|i⟩"),
        ((0, -BLOCH_RADIUS - 0.06, 0), COLOR_SHADOW_Y, "|−i⟩"),
    ]
    for pos, color, _label in axis_markers:
        scene.add(create_sphere(pos, 0.03), color=color, opacity=0.7)

    # State vector endpoint
    state_sphere = create_sphere(tuple(bv), 0.07)
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.95)

    # State vector line (trail from origin to state)
    state_line_pts = array([[0, 0, 0], bv])
    state_line = create_trail_mesh(state_line_pts, width=0.015)
    scene.add(state_line, color=COLOR_STATE, opacity=0.7)

    # Shadow point on floor
    shadow_sphere = create_sphere((bv[0], bv[1], SHADOW_FLOOR_Z), 0.06)
    scene.add(shadow_sphere, color=COLOR_SHADOW_Z, opacity=0.7)

    # Shadow projection line (dashed-like: thin trail from state to shadow)
    shadow_line_pts = array([bv, [bv[0], bv[1], SHADOW_FLOOR_Z]])
    shadow_line = create_trail_mesh(shadow_line_pts, width=0.004)
    shadow_line_id = scene.add(shadow_line, color=COLOR_LIGHT, opacity=0.25)

    # Light direction indicator
    light_sphere = create_sphere((0, 0, BLOCH_RADIUS + 0.5), 0.05)
    scene.add(light_sphere, color=COLOR_LIGHT, opacity=0.8)

    # Probability bar indicators on the floor
    # Two spheres representing P(+) and P(-) bars
    bar_plus = create_sphere((0.3, -0.3, SHADOW_FLOOR_Z), BAR_WIDTH)
    bar_minus = create_sphere((-0.3, -0.3, SHADOW_FLOOR_Z), BAR_WIDTH)
    scene.add(bar_plus, color=COLOR_BAR_0, opacity=0.8)
    scene.add(bar_minus, color=COLOR_BAR_1, opacity=0.8)

    scene.add_light(position=(3, -4, 5), intensity=0.7, directional=True)
    scene.add_light(position=(-3, 3, 3), intensity=0.4, directional=True)

    scene.camera(
        position=(4.0, -4.0, 3.5),
        focal_point=(0, 0, 0),
    )

    # =========================================================================
    # Animation — rotate measurement axis
    # =========================================================================

    ch = Choreography(scene, frame_rate=FRAME_RATE)
    ch.fade_in(DURATION_FADE_IN)

    bv_unit = bv / BLOCH_RADIUS

    # Rotate the measurement axis in the XZ plane
    n_frames = int(DURATION_ROTATION * FRAME_RATE)
    for frame in range(n_frames):
        angle = 2 * pi * frame / n_frames

        # Measurement axis rotates in XZ plane
        meas_axis = array([sin(angle), 0.0, cos(angle)])

        # Probability in this basis
        p_plus, p_minus = probabilities_in_basis(bv_unit, meas_axis)

        # Shadow: project Bloch vector onto plane perpendicular to meas_axis
        shadow_3d = project_shadow(bv_unit, meas_axis)

        # Place shadow on the floor
        shadow_x = shadow_3d[0]
        shadow_y = shadow_3d[1]
        update_sphere(shadow_sphere, (shadow_x, shadow_y, SHADOW_FLOOR_Z), 0.06)

        # Update shadow projection line
        scene.remove(shadow_line_id)
        new_line_pts = array([bv, [shadow_x, shadow_y, SHADOW_FLOOR_Z]])
        shadow_line_new = create_trail_mesh(new_line_pts, width=0.004)
        shadow_line_id = scene.add(shadow_line_new, color=COLOR_LIGHT, opacity=0.25)

        # Light indicator: sits above the measurement axis direction
        light_pos = meas_axis * (BLOCH_RADIUS + 0.5)
        update_sphere(light_sphere, tuple(light_pos), 0.05)

        # Bar heights: P(+) and P(-) as sphere radii
        r_plus = BAR_WIDTH + p_plus * BAR_MAX_HEIGHT * 0.3
        r_minus = BAR_WIDTH + p_minus * BAR_MAX_HEIGHT * 0.3
        bar_plus_x = meas_axis[0] * 0.5 + 0.3
        bar_minus_x = -meas_axis[0] * 0.5 - 0.3
        update_sphere(
            bar_plus,
            (bar_plus_x, -1.2, SHADOW_FLOOR_Z + r_plus),
            r_plus,
        )
        update_sphere(
            bar_minus,
            (bar_minus_x, -1.2, SHADOW_FLOOR_Z + r_minus),
            r_minus,
        )

        scene.capture(ch.t)
        ch._t += ch._dt

    ch.hold(DURATION_HOLD)
    print()

    return scene


# =============================================================================
# Scene — Three bases side by side
# =============================================================================


def create_bases_scene():
    """
    Show Z, X, Y measurement shadows sequentially.

    For each basis, hold the shadow and show probability bars.
    Transitions smoothly between bases with the shadow morphing.
    """
    theta_state = pi / 3
    phi_state = pi / 4
    bv = bloch_vector(theta_state, phi_state) * BLOCH_RADIUS
    bv_unit = bv / BLOCH_RADIUS

    bases = [
        ("Z", array([0.0, 0.0, 1.0]), "|0⟩", "|1⟩", COLOR_SHADOW_Z),
        ("X", array([1.0, 0.0, 0.0]), "|+⟩", "|−⟩", COLOR_SHADOW_X),
        ("Y", array([0.0, 1.0, 0.0]), "|i⟩", "|−i⟩", COLOR_SHADOW_Y),
    ]

    print()
    print("Measurement as Shadow — Three Bases")
    print("=" * 38)
    print()
    print(f"  State: θ={theta_state / pi:.2f}π, φ={phi_state / pi:.2f}π")
    print(f"  Bloch: ({bv[0]:.3f}, {bv[1]:.3f}, {bv[2]:.3f})")
    print()
    for name, axis, label_p, label_m, _color in bases:
        p_plus, p_minus = probabilities_in_basis(bv_unit, axis)
        print(f"  {name}-basis: P({label_p})={p_plus:.3f}, P({label_m})={p_minus:.3f}")
    print()

    # =========================================================================
    # Scene setup
    # =========================================================================

    scene = Scene(
        frame_rate=FRAME_RATE,
        theme="obsidian",
        size=LARGE_SQUARE,
        show_basis=False,
    )

    # Bloch sphere
    for circ in create_bloch_wireframe():
        trail = create_trail_mesh(circ, width=0.005)
        scene.add(trail, color=COLOR_BLOCH_WIRE, opacity=0.2)

    # State
    state_sphere = create_sphere(tuple(bv), 0.07)
    scene.add(state_sphere, color=COLOR_STATE, opacity=0.95)
    state_line = create_trail_mesh(array([[0, 0, 0], bv]), width=0.015)
    scene.add(state_line, color=COLOR_STATE, opacity=0.7)

    # Shadow and light (will be updated)
    shadow_sphere = create_sphere((0, 0, SHADOW_FLOOR_Z), 0.06)
    scene.add(shadow_sphere, color=COLOR_SHADOW_Z, opacity=0.7)

    light_sphere = create_sphere((0, 0, BLOCH_RADIUS + 0.5), 0.05)
    scene.add(light_sphere, color=COLOR_LIGHT, opacity=0.8)

    # Probability bars
    bar_plus = create_sphere((0.5, -1.5, SHADOW_FLOOR_Z + 0.1), 0.1)
    bar_minus = create_sphere((-0.5, -1.5, SHADOW_FLOOR_Z + 0.1), 0.1)
    scene.add(bar_plus, color=COLOR_BAR_0, opacity=0.8)
    scene.add(bar_minus, color=COLOR_BAR_1, opacity=0.8)

    # Shadow line
    init_shadow = project_shadow(bv_unit, bases[0][1])
    shadow_line_pts = array([bv, [init_shadow[0], init_shadow[1], SHADOW_FLOOR_Z]])
    shadow_line = create_trail_mesh(shadow_line_pts, width=0.004)
    shadow_line_id = scene.add(shadow_line, color=COLOR_LIGHT, opacity=0.25)

    scene.add_light(position=(3, -4, 5), intensity=0.7, directional=True)
    scene.add_light(position=(-3, 3, 3), intensity=0.4, directional=True)

    scene.camera(
        position=(4.0, -4.0, 3.5),
        focal_point=(0, 0, 0),
    )

    # =========================================================================
    # Animation — cycle through bases
    # =========================================================================

    ch = Choreography(scene, frame_rate=FRAME_RATE)
    ch.fade_in(DURATION_FADE_IN)

    for basis_idx, (name, axis, label_p, label_m, _color) in enumerate(bases):
        print(f"  Showing {name}-basis: {label_p}/{label_m}")

        p_plus, p_minus = probabilities_in_basis(bv_unit, axis)
        shadow_3d = project_shadow(bv_unit, axis)

        # Transition to this basis
        if basis_idx > 0:
            prev_axis = bases[basis_idx - 1][1]

            n_trans = int(DURATION_TRANSITION * FRAME_RATE)
            for frame in range(n_trans):
                t = ease_in_out_cubic((frame + 1) / n_trans)

                # Interpolate measurement axis
                cur_axis = (1 - t) * prev_axis + t * axis
                a_len = sqrt(float(cur_axis @ cur_axis))
                if a_len > 1e-10:
                    cur_axis = cur_axis / a_len

                cur_shadow = project_shadow(bv_unit, cur_axis)
                cur_p_plus, cur_p_minus = probabilities_in_basis(bv_unit, cur_axis)

                update_sphere(
                    shadow_sphere,
                    (cur_shadow[0], cur_shadow[1], SHADOW_FLOOR_Z),
                    0.06,
                )

                light_pos = cur_axis * (BLOCH_RADIUS + 0.5)
                update_sphere(light_sphere, tuple(light_pos), 0.05)

                r_p = BAR_WIDTH + cur_p_plus * 0.25
                r_m = BAR_WIDTH + cur_p_minus * 0.25
                update_sphere(bar_plus, (0.5, -1.5, SHADOW_FLOOR_Z + r_p), r_p)
                update_sphere(bar_minus, (-0.5, -1.5, SHADOW_FLOOR_Z + r_m), r_m)

                scene.remove(shadow_line_id)
                new_pts = array([bv, [cur_shadow[0], cur_shadow[1], SHADOW_FLOOR_Z]])
                shadow_line_new = create_trail_mesh(new_pts, width=0.004)
                shadow_line_id = scene.add(shadow_line_new, color=COLOR_LIGHT, opacity=0.25)

                scene.capture(ch.t)
                ch._t += ch._dt

        # Hold this basis
        update_sphere(
            shadow_sphere,
            (shadow_3d[0], shadow_3d[1], SHADOW_FLOOR_Z),
            0.06,
        )
        light_pos = axis * (BLOCH_RADIUS + 0.5)
        update_sphere(light_sphere, tuple(light_pos), 0.05)

        r_p = BAR_WIDTH + p_plus * 0.25
        r_m = BAR_WIDTH + p_minus * 0.25
        update_sphere(bar_plus, (0.5, -1.5, SHADOW_FLOOR_Z + r_p), r_p)
        update_sphere(bar_minus, (-0.5, -1.5, SHADOW_FLOOR_Z + r_m), r_m)

        scene.remove(shadow_line_id)
        new_pts = array([bv, [shadow_3d[0], shadow_3d[1], SHADOW_FLOOR_Z]])
        shadow_line_new = create_trail_mesh(new_pts, width=0.004)
        shadow_line_id = scene.add(shadow_line_new, color=COLOR_LIGHT, opacity=0.25)

        ch.hold(DURATION_PER_BASIS)

    ch.hold(DURATION_HOLD)
    print()

    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the measurement shadow visualization."""
    parser = argparse.ArgumentParser(
        description="Measurement as Shadow — Projection Visualization",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--rotate",
        action="store_true",
        default=True,
        help="Rotate measurement basis continuously (default)",
    )
    group.add_argument(
        "--bases",
        action="store_true",
        help="Show Z, X, Y bases sequentially",
    )
    args = parser.parse_args()

    if args.bases:
        scene = create_bases_scene()
    else:
        scene = create_rotate_scene()

    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
