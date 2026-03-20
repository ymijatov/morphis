"""
Animation choreography for quantum circuit visualizations.

Extracts the repeated animation boilerplate (fade-in, gate-by-gate
trajectory animation, sweep, hold) into a reusable sequencer.

Usage::

    ch = Choreography(scene, frame_rate=60)
    ch.fade_in(2.0)
    ch.animate_gate_sequence(
        gates=[("H⊗I", HI, False), ("CNOT", CNOT, True)],
        initial_state=state_00,
        embedding_fn=state_to_toroid,
        state_sphere=sphere,
        sphere_radius=0.06,
    )
    ch.hold(4.0)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from numpy import array

from morphis.quantum.circuit import compute_trajectory, fit_gate_plane
from morphis.quantum.geometry import (
    create_disc_mesh,
    create_trail_mesh,
    update_sphere,
)
from morphis.utils.easing import ease_in_out_cubic


if TYPE_CHECKING:
    from morphis.elements.surface import Surface
    from morphis.visuals.scene import Scene


# Gate descriptor: (label, gate_matrix, is_entangling)
GateStep = tuple[str, any, bool]


class Choreography:
    """
    Reusable animation sequencer for quantum visualizations.

    Wraps a Scene and manages frame timing. Provides high-level methods
    for common animation patterns: fade-in, gate sequences, parameter
    sweeps, and hold frames.

    All methods advance the internal clock and call ``scene.capture(t)``
    at the configured frame rate.
    """

    def __init__(
        self,
        scene: Scene,
        frame_rate: int = 60,
    ):
        self._scene = scene
        self._frame_rate = frame_rate
        self._dt = 1.0 / frame_rate
        self._t = 0.0

    # =========================================================================
    # Properties
    # =========================================================================

    @property
    def t(self) -> float:
        """Current animation time in seconds."""
        return self._t

    @property
    def scene(self) -> Scene:
        """The wrapped Scene instance."""
        return self._scene

    # =========================================================================
    # Primitive timing
    # =========================================================================

    def hold(self, duration: float) -> None:
        """Capture static frames for the given duration."""
        n_frames = int(duration * self._frame_rate)
        for _ in range(n_frames):
            self._scene.capture(self._t)
            self._t += self._dt

    def fade_in(self, duration: float) -> None:
        """Hold frames while the scene renders (visual fade-in period)."""
        self.hold(duration)

    # =========================================================================
    # Trajectory animation
    # =========================================================================

    def animate_trajectory(
        self,
        trajectory,
        updater: Callable[[int, float], None],
        duration: float = 2.5,
        easing: Callable[[float], float] | None = None,
    ) -> None:
        """
        Animate along a precomputed trajectory with easing.

        Args:
            trajectory: Array of shape (N, 3) — embedded positions.
            updater: Called as ``updater(traj_index, progress)`` each frame.
                     Responsible for updating visual elements.
            duration: Animation duration in seconds.
            easing: Easing function (default: ease_in_out_cubic).
        """
        if easing is None:
            easing = ease_in_out_cubic

        trajectory = array(trajectory)
        n_frames = int(duration * self._frame_rate)
        n_points = len(trajectory)

        for frame in range(n_frames):
            progress = easing((frame + 1) / n_frames)
            idx = min(int(progress * (n_points - 1)), n_points - 1)

            updater(idx, progress)

            self._scene.capture(self._t)
            self._t += self._dt

    def animate_sweep(
        self,
        positions,
        updater: Callable[[int, float], None],
        duration: float = 10.0,
        easing: Callable[[float], float] | None = None,
    ) -> None:
        """
        Animate through a precomputed array of positions (parameter sweep).

        Same as animate_trajectory but semantically for continuous sweeps
        rather than single gate applications.

        Args:
            positions: Array of shape (N, 3) — sweep positions.
            updater: Called as ``updater(index, progress)`` each frame.
            duration: Sweep duration in seconds.
            easing: Easing function (default: ease_in_out_cubic).
        """
        self.animate_trajectory(positions, updater, duration, easing)

    def animate_interpolation(
        self,
        start_values,
        end_values,
        updater: Callable,
        duration: float = 2.0,
        easing: Callable[[float], float] | None = None,
    ) -> None:
        """
        Animate a linear interpolation between two value arrays.

        Useful for amplitude animations (Grover oracle/diffusion) where
        you interpolate between amplitude snapshots.

        Args:
            start_values: Array of start values.
            end_values: Array of end values.
            updater: Called as ``updater(interpolated_values, progress)``
                     each frame.
            duration: Animation duration in seconds.
            easing: Easing function (default: ease_in_out_cubic).
        """
        if easing is None:
            easing = ease_in_out_cubic

        start = array(start_values, dtype=float)
        end = array(end_values, dtype=float)
        n_frames = int(duration * self._frame_rate)

        for frame in range(n_frames):
            progress = easing((frame + 1) / n_frames)
            values = start + progress * (end - start)

            updater(values, progress)

            self._scene.capture(self._t)
            self._t += self._dt

    # =========================================================================
    # Gate sequence animation
    # =========================================================================

    def animate_gate_sequence(
        self,
        gates: list[GateStep],
        initial_state,
        embedding_fn: Callable,
        state_sphere: Surface,
        sphere_radius: float = 0.06,
        gate_duration: float = 2.5,
        pause_duration: float = 1.0,
        trail_color=(0.7, 0.65, 0.3),
        trail_opacity: float = 0.4,
        trail_width: float = 0.006,
        disc_radius: float = 0.5,
        disc_opacity: float = 0.2,
        disc_color_local=(0.3, 0.75, 0.35),
        disc_color_entangling=(0.85, 0.25, 0.2),
        n_traj_points: int = 64,
        easing: Callable[[float], float] | None = None,
        on_gate_start: Callable[[int, str], None] | None = None,
        on_gate_end: Callable[[int, str], None] | None = None,
    ) -> list:
        """
        Animate a sequence of quantum gates with trajectory trails and discs.

        For each gate: computes the eigendecomposition trajectory through the
        embedding, shows a gate disc (green=local, red=entangling), animates
        the state sphere along the trajectory with easing, then removes
        temporaries and pauses.

        Args:
            gates: List of (label, gate_matrix, is_entangling) tuples.
            initial_state: Starting state vector.
            embedding_fn: Maps state vector → 3D coordinates.
            state_sphere: The Surface sphere to animate.
            sphere_radius: Radius for update_sphere calls.
            gate_duration: Seconds per gate animation.
            pause_duration: Seconds to pause between gates.
            trail_color: RGB color for trajectory trails.
            trail_opacity: Opacity for trajectory trails.
            trail_width: Width of trail mesh strips.
            disc_radius: Radius of gate indicator discs.
            disc_opacity: Opacity of gate indicator discs.
            disc_color_local: RGB color for local gate discs.
            disc_color_entangling: RGB color for entangling gate discs.
            n_traj_points: Number of trajectory interpolation points.
            easing: Easing function (default: ease_in_out_cubic).
            on_gate_start: Optional callback(gate_index, label) before each gate.
            on_gate_end: Optional callback(gate_index, label) after each gate.

        Returns:
            List of states after each gate (including initial state at index 0).
        """
        state = array(initial_state, dtype=complex)
        states = [state.copy()]

        for gate_idx, (label, gate, is_ent) in enumerate(gates):
            if on_gate_start is not None:
                on_gate_start(gate_idx, label)

            # Compute trajectory
            traj = compute_trajectory(state, gate, embedding_fn, n_traj_points)
            center, normal, _ = fit_gate_plane(traj)

            # Add temporary visuals
            disc_color = disc_color_entangling if is_ent else disc_color_local
            disc = create_disc_mesh(center, normal, radius=disc_radius)
            disc_id = self._scene.add(disc, color=disc_color, opacity=disc_opacity)

            trail = create_trail_mesh(traj, width=trail_width)
            trail_id = self._scene.add(trail, color=trail_color, opacity=trail_opacity)

            # Animate along trajectory
            def _make_updater(sphere, radius, trajectory):
                def _updater(idx, _progress):
                    pos = trajectory[idx]
                    update_sphere(sphere, tuple(pos), radius)

                return _updater

            self.animate_trajectory(
                traj,
                _make_updater(state_sphere, sphere_radius, traj),
                duration=gate_duration,
                easing=easing,
            )

            # Pause
            self.hold(pause_duration)

            # Clean up temporaries
            self._scene.remove(disc_id)
            self._scene.remove(trail_id)

            # Advance state
            state = gate @ state
            states.append(state.copy())

            if on_gate_end is not None:
                on_gate_end(gate_idx, label)

        return states

    def animate_sphere_sweep(
        self,
        positions,
        state_sphere: Surface,
        sphere_radius: float = 0.06,
        duration: float = 10.0,
        easing: Callable[[float], float] | None = None,
    ) -> None:
        """
        Convenience: animate a state sphere through precomputed positions.

        Args:
            positions: Array of (N, 3) positions.
            state_sphere: The Surface sphere to animate.
            sphere_radius: Radius for update_sphere calls.
            duration: Animation duration in seconds.
            easing: Easing function (default: ease_in_out_cubic).
        """
        positions = array(positions)

        def _updater(idx, _progress):
            update_sphere(state_sphere, tuple(positions[idx]), sphere_radius)

        self.animate_trajectory(positions, _updater, duration, easing)
