"""
Hopf Fibration — Where Phase Lives

Visualizes the Hopf fibration S³ → S² which reveals the hidden phase
degree of freedom that the Bloch sphere discards. Every point on the
Bloch sphere has a *circle* of states above it in S³ (the fiber),
differing only by global phase. Via stereographic projection S³ → R³,
these fibers become linked circles — the linking is a topological
invariant that encodes the non-trivial topology of qubit state space.

Three modes:

  --fibers (default)  Show Hopf fibers over a great circle on the Bloch
                      sphere. Each fiber is a ribbon whose twist angle
                      encodes the phase. Fibers over nearby points are
                      visibly linked (Hopf link), showing how topology
                      connects neighboring quantum states.

  --gate             Animate a gate sequence (H → Z → H, i.e. Grover on
                      1 qubit) and show the fiber evolving in real time.
                      The fiber sweeps through S³ as the state rotates on
                      the Bloch sphere — phase is visible as the ribbon's
                      twist during the journey.

  --weave            Show the full Hopf structure: fibers over the north
                      pole, south pole, equator, and two intermediate
                      latitudes, creating a woven pattern of linked circles
                      that reveals the S³ topology.

The math:
  |ψ⟩ = α|0⟩ + β|1⟩ ∈ S³ ⊂ C²
  Hopf map π: (α,β) → (2Re(α*β), 2Im(α*β), |α|²−|β|²) ∈ S²
  Fiber: {e^{iφ}|ψ⟩ : φ ∈ [0,2π)} — all map to same Bloch point
  Stereographic: (a,b,c,d) → (a/(1−d), b/(1−d), c/(1−d))

Run:
  uv run python -m morphis.examples.quantum.hopf_fibration
  uv run python -m morphis.examples.quantum.hopf_fibration --gate
  uv run python -m morphis.examples.quantum.hopf_fibration --weave
"""

import argparse

from numpy import (
    array,
    cos,
    linspace,
    pi,
    sin,
    sqrt,
)

from morphis.quantum import (
    Choreography,
    create_ribbon,
    create_sphere,
    create_trail_mesh,
    hopf_fiber,
    hopf_fiber_from_bloch,
    hopf_map,
    update_sphere,
)
from morphis.visuals import LARGE_SQUARE, Scene


# =============================================================================
# Configuration
# =============================================================================

FRAME_RATE = 60

# Timing
DURATION_FADE_IN = 2.0
DURATION_GATE = 3.0
PAUSE_GATE = 1.0
HOLD_FINAL = 5.0

# Bloch sphere wireframe
BLOCH_RADIUS = 0.8
BLOCH_OPACITY = 0.07

# Fiber appearance
N_FIBER_POINTS = 128
RIBBON_WIDTH = 0.035
FIBER_OPACITY = 0.75

# Colors
COLOR_BLOCH_SPHERE = (0.5, 0.5, 0.55)  # Steel grey
COLOR_STATE_POINT = (0.95, 0.85, 0.2)  # Gold
COLOR_NORTH_FIBER = (0.2, 0.6, 0.9)  # Blue (|0⟩)
COLOR_SOUTH_FIBER = (0.9, 0.3, 0.2)  # Red (|1⟩)
COLOR_EQUATOR_FIBER = (0.3, 0.8, 0.4)  # Green (|+⟩ etc.)
COLOR_MID_FIBER = (0.85, 0.65, 0.2)  # Gold (intermediate)
COLOR_ACTIVE_FIBER = (0.95, 0.4, 0.85)  # Magenta (current state)

# Colormap for fiber arrays
FIBER_COLORS = [
    (0.2, 0.5, 0.9),  # Blue
    (0.3, 0.8, 0.4),  # Green
    (0.9, 0.8, 0.2),  # Yellow
    (0.9, 0.5, 0.2),  # Orange
    (0.9, 0.3, 0.3),  # Red
    (0.7, 0.3, 0.9),  # Purple
    (0.3, 0.9, 0.8),  # Cyan
    (0.9, 0.4, 0.7),  # Pink
]


# =============================================================================
# Bloch sphere wireframe
# =============================================================================


def create_bloch_wireframe(radius=BLOCH_RADIUS, n_circles=3, n_points=64):
    """Create great circle trails to suggest the Bloch sphere."""
    trails = []

    # XY great circle (equator)
    pts = []
    for i in range(n_points + 1):
        angle = 2 * pi * i / n_points
        pts.append([radius * cos(angle), radius * sin(angle), 0.0])
    trails.append(array(pts))

    # XZ great circle
    pts = []
    for i in range(n_points + 1):
        angle = 2 * pi * i / n_points
        pts.append([radius * cos(angle), 0.0, radius * sin(angle)])
    trails.append(array(pts))

    # YZ great circle
    pts = []
    for i in range(n_points + 1):
        angle = 2 * pi * i / n_points
        pts.append([0.0, radius * cos(angle), radius * sin(angle)])
    trails.append(array(pts))

    return trails


# =============================================================================
# Scene — Fibers over a great circle
# =============================================================================


def create_fibers_scene():
    """
    Show Hopf fibers over a great circle on the Bloch sphere.

    Picks 8 equally spaced points along the XZ great circle (from
    |0⟩ through |+⟩ to |1⟩ through |−⟩ and back). For each point,
    draws its Hopf fiber as a colored ribbon in R³.

    The fibers are visibly linked — nearby fibers thread through
    each other like chain links, revealing the non-trivial topology
    of S³ (the Hopf invariant).
    """
    n_fibers = 8

    print()
    print("Hopf Fibration — Fibers Over a Great Circle")
    print("=" * 48)
    print()
    print("  The Bloch sphere hides phase. The Hopf fibration reveals it.")
    print("  Each Bloch sphere point has a CIRCLE of states above it in S³.")
    print("  Nearby fibers are linked — topology makes phase physical.")
    print()

    # Points along the XZ great circle on the Bloch sphere
    # theta goes from 0 (|0⟩) to π (|1⟩)
    thetas = linspace(0, 2 * pi, n_fibers, endpoint=False)
    states_info = []

    for i, theta in enumerate(thetas):
        # State on XZ great circle: phi_bloch = 0
        alpha = complex(cos(theta / 2), 0)
        beta = complex(sin(theta / 2), 0)

        bloch_pt = hopf_map(alpha, beta)
        fiber_pts = hopf_fiber(alpha, beta, N_FIBER_POINTS)

        states_info.append({
            "alpha": alpha,
            "beta": beta,
            "bloch": bloch_pt,
            "fiber": fiber_pts,
            "color": FIBER_COLORS[i % len(FIBER_COLORS)],
        })

        label = f"|ψ_{i}⟩"
        print(f"  {label}: θ={theta / pi:.2f}π  Bloch=({bloch_pt[0]:+.2f}, {bloch_pt[1]:+.2f}, {bloch_pt[2]:+.2f})")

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

    # Bloch sphere wireframe (scaled to sit at origin for reference)
    bloch_circles = create_bloch_wireframe()
    for circ in bloch_circles:
        trail = create_trail_mesh(circ, width=0.005)
        scene.add(trail, color=COLOR_BLOCH_SPHERE, opacity=0.2)

    # State markers on Bloch sphere
    for info in states_info:
        bp = info["bloch"] * BLOCH_RADIUS
        s = create_sphere(tuple(bp), 0.04)
        scene.add(s, color=info["color"], opacity=0.9)

    # Hopf fibers as ribbons
    # Scale the fibers down to fit nicely alongside the Bloch sphere
    scale = 0.5
    offset = array([2.5, 0.0, 0.0])  # Offset fibers to the right

    for info in states_info:
        fiber_scaled = info["fiber"] * scale + offset
        ribbon = create_ribbon(fiber_scaled, width=RIBBON_WIDTH)
        scene.add(ribbon, color=info["color"], opacity=FIBER_OPACITY)

        # Also add a thin trail for the fiber center line
        trail = create_trail_mesh(fiber_scaled, width=0.003)
        scene.add(trail, color=info["color"], opacity=0.4)

    # Labels via small spheres at key positions
    # North pole (|0⟩) marker
    scene.add(create_sphere((0, 0, BLOCH_RADIUS + 0.08), 0.03), color=COLOR_NORTH_FIBER, opacity=0.8)
    # South pole (|1⟩) marker
    scene.add(create_sphere((0, 0, -BLOCH_RADIUS - 0.08), 0.03), color=COLOR_SOUTH_FIBER, opacity=0.8)

    scene.add_light(position=(5, -5, 4), intensity=0.7, directional=True)
    scene.add_light(position=(-3, 3, 3), intensity=0.4, directional=True)
    scene.add_light(position=(0, 0, -5), intensity=0.2, directional=True)

    scene.camera(
        position=(4.0, -5.0, 3.5),
        focal_point=(1.2, 0, 0),
    )

    # Simple hold animation
    ch = Choreography(scene, frame_rate=FRAME_RATE)
    ch.fade_in(DURATION_FADE_IN)
    ch.hold(HOLD_FINAL * 2)

    return scene


# =============================================================================
# Scene — Gate animation with fiber evolution
# =============================================================================


def create_gate_scene():
    """
    Animate H → Z → H (Grover 1-qubit) showing the fiber evolving.

    As the state rotates on the Bloch sphere, the fiber circle in S³
    sweeps through different positions. The ribbon's twist angle changes
    as phase accumulates. Ghost fibers at the start and end states
    remain for reference.
    """
    print()
    print("Hopf Fibration — Gate Animation (H → Z → H)")
    print("=" * 50)
    print()
    print("  |0⟩ → H → |+⟩ → Z → |−⟩ → H → |1⟩")
    print()
    print("  Watch the fiber circle sweep through S³ as the state")
    print("  rotates on the Bloch sphere. Phase becomes visible as")
    print("  the twist and position of the fiber ribbon.")
    print()

    # Gate matrices (1-qubit)
    H_gate = array([[1, 1], [1, -1]], dtype=complex) / sqrt(2)
    Z_gate = array([[1, 0], [0, -1]], dtype=complex)

    gates = [
        ("H", H_gate),
        ("Z", Z_gate),
        ("H", H_gate),
    ]

    # Compute trajectory of states
    state = array([1, 0], dtype=complex)  # |0⟩
    states = [state.copy()]
    for _name, gate in gates:
        state = gate @ state
        states.append(state.copy())

    for i, s in enumerate(states):
        bp = hopf_map(s[0], s[1])
        print(f"  State {i}: α={s[0]:+.3f} β={s[1]:+.3f}  Bloch=({bp[0]:+.2f},{bp[1]:+.2f},{bp[2]:+.2f})")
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
    bloch_circles = create_bloch_wireframe()
    for circ in bloch_circles:
        trail = create_trail_mesh(circ, width=0.005)
        scene.add(trail, color=COLOR_BLOCH_SPHERE, opacity=0.2)

    # Ghost fibers for start (|0⟩) and end (|1⟩) states
    scale = 0.5
    offset = array([2.5, 0.0, 0.0])

    start_fiber = hopf_fiber(states[0][0], states[0][1], N_FIBER_POINTS)
    end_fiber = hopf_fiber(states[-1][0], states[-1][1], N_FIBER_POINTS)

    start_ribbon = create_ribbon(start_fiber * scale + offset, width=RIBBON_WIDTH)
    scene.add(start_ribbon, color=COLOR_NORTH_FIBER, opacity=0.15)

    end_ribbon = create_ribbon(end_fiber * scale + offset, width=RIBBON_WIDTH)
    scene.add(end_ribbon, color=COLOR_SOUTH_FIBER, opacity=0.15)

    # State marker on Bloch sphere
    bp = hopf_map(states[0][0], states[0][1]) * BLOCH_RADIUS
    bloch_marker = create_sphere(tuple(bp), 0.05)
    scene.add(bloch_marker, color=COLOR_STATE_POINT, opacity=0.9)

    # Active fiber (will be updated)
    active_fiber_pts = hopf_fiber(states[0][0], states[0][1], N_FIBER_POINTS)
    active_ribbon = create_ribbon(active_fiber_pts * scale + offset, width=RIBBON_WIDTH * 1.5)
    active_ribbon_id = scene.add(active_ribbon, color=COLOR_ACTIVE_FIBER, opacity=0.8)

    scene.add_light(position=(5, -5, 4), intensity=0.7, directional=True)
    scene.add_light(position=(-3, 3, 3), intensity=0.4, directional=True)

    scene.camera(
        position=(4.0, -5.0, 3.5),
        focal_point=(1.2, 0, 0),
    )

    # =========================================================================
    # Animation
    # =========================================================================

    ch = Choreography(scene, frame_rate=FRAME_RATE)
    ch.fade_in(DURATION_FADE_IN)
    ch.hold(1.0)

    n_interp = 48  # Interpolation steps per gate

    for gate_idx, (name, _gate) in enumerate(gates):
        print(f"  Animating gate: {name}")
        state_before = states[gate_idx]
        state_after = states[gate_idx + 1]

        # Precompute interpolated states
        interp_states = []
        for k in range(n_interp + 1):
            t_val = k / n_interp
            # Linear interpolation of state vector, then normalize
            s_interp = (1 - t_val) * state_before + t_val * state_after
            norm = sqrt(float((s_interp.conj() @ s_interp).real))
            if norm > 1e-10:
                s_interp = s_interp / norm
            interp_states.append(s_interp)

        # Precompute fibers and Bloch points
        interp_fibers = []
        interp_bloch = []
        for s in interp_states:
            interp_fibers.append(hopf_fiber(s[0], s[1], N_FIBER_POINTS))
            interp_bloch.append(hopf_map(s[0], s[1]) * BLOCH_RADIUS)

        # Animate
        n_frames = int(DURATION_GATE * FRAME_RATE)
        from morphis.utils.easing import ease_in_out_cubic

        for frame in range(n_frames):
            progress = ease_in_out_cubic((frame + 1) / n_frames)
            idx = min(int(progress * n_interp), n_interp)

            # Update Bloch marker
            bp_current = interp_bloch[idx]
            update_sphere(bloch_marker, tuple(bp_current), 0.05)

            # Update fiber ribbon — remove old, add new
            scene.remove(active_ribbon_id)
            fiber_current = interp_fibers[idx]
            active_ribbon = create_ribbon(
                fiber_current * scale + offset,
                width=RIBBON_WIDTH * 1.5,
            )
            active_ribbon_id = scene.add(active_ribbon, color=COLOR_ACTIVE_FIBER, opacity=0.8)

            scene.capture(ch.t)
            ch._t += ch._dt

        ch.hold(PAUSE_GATE)

    ch.hold(HOLD_FINAL)
    print()

    return scene


# =============================================================================
# Scene — Full Hopf weave
# =============================================================================


def create_weave_scene():
    """
    Show the full Hopf structure: fibers at multiple latitudes.

    Draws fibers over:
    - North pole (|0⟩): a single circle at "infinity" (large ring)
    - South pole (|1⟩): a straight line through the origin (near the
      projection pole)
    - Equator: 4 fibers equally spaced
    - Two intermediate latitudes: 4 fibers each

    The result is a woven pattern of linked circles that reveals
    the non-trivial topology of S³. The linking pattern is the
    Hopf invariant = 1.
    """
    print()
    print("Hopf Fibration — Full Weave Structure")
    print("=" * 42)
    print()
    print("  Fibers at 5 latitudes (20 fibers total):")
    print("  • North pole |0⟩: 1 fiber (the 'core' circle)")
    print("  • θ = π/4: 4 fibers")
    print("  • Equator θ = π/2: 4 fibers (|+⟩, |i⟩, |−⟩, |−i⟩)")
    print("  • θ = 3π/4: 4 fibers")
    print("  • South pole |1⟩: 1 fiber (the 'axis' line)")
    print()
    print("  Every pair of fibers is linked exactly once (Hopf invariant = 1).")
    print("  This is the topology that makes qubit phase physical.")
    print()

    scale = 0.6
    offset = array([0.0, 0.0, 0.0])

    # Collect all fibers with colors
    all_fibers = []

    # North pole: theta = 0.01 (avoid singularity)
    fiber = hopf_fiber_from_bloch(0.05, 0.0, N_FIBER_POINTS)
    all_fibers.append((fiber, COLOR_NORTH_FIBER, 0.6, "north"))

    # Latitude theta = pi/4
    for k in range(4):
        phi = k * pi / 2
        fiber = hopf_fiber_from_bloch(pi / 4, phi, N_FIBER_POINTS)
        # Blend between blue and green
        t = k / 4
        color = (
            0.2 + 0.1 * t,
            0.5 + 0.3 * t,
            0.9 - 0.5 * t,
        )
        all_fibers.append((fiber, color, 0.55, f"lat45_{k}"))

    # Equator theta = pi/2
    equator_colors = [
        COLOR_EQUATOR_FIBER,  # |+⟩
        (0.3, 0.7, 0.9),  # |i⟩
        (0.9, 0.7, 0.2),  # |−⟩
        (0.8, 0.3, 0.7),  # |−i⟩
    ]
    for k in range(4):
        phi = k * pi / 2
        fiber = hopf_fiber_from_bloch(pi / 2, phi, N_FIBER_POINTS)
        all_fibers.append((fiber, equator_colors[k], 0.65, f"eq_{k}"))

    # Latitude theta = 3*pi/4
    for k in range(4):
        phi = k * pi / 2
        fiber = hopf_fiber_from_bloch(3 * pi / 4, phi, N_FIBER_POINTS)
        color = (
            0.9 - 0.4 * (k / 4),
            0.3 + 0.2 * (k / 4),
            0.2 + 0.3 * (k / 4),
        )
        all_fibers.append((fiber, color, 0.55, f"lat135_{k}"))

    # South pole: theta = pi - 0.01
    fiber = hopf_fiber_from_bloch(pi - 0.05, 0.0, N_FIBER_POINTS)
    all_fibers.append((fiber, COLOR_SOUTH_FIBER, 0.6, "south"))

    print(f"  Total fibers: {len(all_fibers)}")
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

    for fiber_pts, color, opacity, _label in all_fibers:
        fiber_scaled = fiber_pts * scale + offset
        ribbon = create_ribbon(fiber_scaled, width=RIBBON_WIDTH * 0.8)
        scene.add(ribbon, color=color, opacity=opacity)

        trail = create_trail_mesh(fiber_scaled, width=0.002)
        scene.add(trail, color=color, opacity=opacity * 0.5)

    scene.add_light(position=(5, -5, 5), intensity=0.7, directional=True)
    scene.add_light(position=(-4, 4, 3), intensity=0.4, directional=True)
    scene.add_light(position=(0, 0, -5), intensity=0.25, directional=True)

    scene.camera(
        position=(4.5, -4.5, 3.5),
        focal_point=(0, 0, 0),
    )

    ch = Choreography(scene, frame_rate=FRAME_RATE)
    ch.fade_in(DURATION_FADE_IN)
    ch.hold(HOLD_FINAL * 2)

    return scene


# =============================================================================
# Main
# =============================================================================


def main():
    """Run the Hopf fibration visualization."""
    parser = argparse.ArgumentParser(
        description="Hopf Fibration — Where Phase Lives",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--fibers",
        action="store_true",
        default=True,
        help="Show fibers over a great circle (default)",
    )
    group.add_argument(
        "--gate",
        action="store_true",
        help="Animate H → Z → H with fiber evolution",
    )
    group.add_argument(
        "--weave",
        action="store_true",
        help="Show full Hopf weave structure",
    )
    args = parser.parse_args()

    if args.gate:
        scene = create_gate_scene()
    elif args.weave:
        scene = create_weave_scene()
    else:
        scene = create_fibers_scene()

    print("Close window or press 'q' to exit.")
    print()
    scene.show()


if __name__ == "__main__":
    main()
