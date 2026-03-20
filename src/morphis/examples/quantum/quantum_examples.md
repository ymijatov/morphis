# Quantum Examples

Seven visualizations that animate quantum algorithms gate-by-gate, mapping abstract state vectors to concrete 3D geometry using the morphis framework.

All examples run from the project root:

```bash
uv run python -m morphis.examples.quantum.<module_name> [flags]
```

---

## Table of Contents

1. [Methodology](#methodology)
2. [Grover's Search — Single-Qubit Bloch Sphere](#grovers-search--single-qubit-bloch-sphere)
3. [Grover's Search — Six-Qubit Scheduling Oracle](#grovers-search--six-qubit-scheduling-oracle)
4. [Grover's Search — Hypercube Amplitude](#grovers-search--hypercube-amplitude)
5. [Entanglement — Cube (3 Qubits)](#entanglement--cube-3-qubits)
6. [Entanglement — Hypercube (2 Qubits)](#entanglement--hypercube-2-qubits)
7. [Entanglement — Toroid (2 Qubits)](#entanglement--toroid-2-qubits)
8. [Quantum Phase Estimation — Cube](#quantum-phase-estimation--cube)

---

## Methodology

### Core Idea

Every _n_-qubit state lives in a 2^_n_-dimensional complex vector space. Direct visualization is impossible beyond a few qubits, so each example chooses a geometric embedding that highlights one aspect of the algorithm:

| Embedding | What it shows | Used by |
|-----------|---------------|---------|
| Bloch sphere | Full single-qubit state (amplitude + phase) | `grover_bloch_1q`, `grover_bloch_6q` |
| Amplitude cube / hypercube | Per-basis-state amplitude at hypercube vertices | `grover_hypercube`, `entanglement_cube` (amp), `qpe_cube` |
| Expectation-value point | State as a point in `<Z_1>, <Z_2>, ...` space | `entanglement_cube` (dive), `entanglement_hypercube` |
| Annular toroid | Qubit angles → torus angles, entanglement → radial depth | `entanglement_toroid` |

### Visual Encoding

Across all examples, the same visual language is reused:

- **Sphere radius** = amplitude `|a_k|` of basis state `k`
- **Sphere color** = complex phase angle (QPE cube only; HSV hue wheel)
- **Green disc** = local (single-qubit) gate being applied
- **Red disc** = entangling (multi-qubit) gate being applied
- **Blue sphere** = state point or centroid tracking probability mass
- **Trail mesh** = trajectory history of the state point / centroid

### Simulation

All quantum circuits are simulated classically. Single-qubit gates are applied by iterating over the 2^_n_ amplitudes and swapping paired components; controlled gates multiply a phase when both control and target bits are set. No external quantum library is needed. The circuit is executed once to produce a list of state-vector snapshots (one per gate), and the animation interpolates between consecutive snapshots.

### Animation

Each gate transition is animated over a fixed duration (typically 0.8 -- 2.5 s at 60 fps). The interpolated quantity depends on the gate:

- **Amplitude-changing gates** (Hadamard, CNOT, SWAP): linearly interpolate complex amplitudes with ease-in-out-cubic easing.
- **Phase-only gates** (CU, CR): amplitudes are unchanged, so a breathing pulse (5% radius oscillation) indicates activity while phase colors rotate smoothly.

---

## Grover's Search -- Single-Qubit Bloch Sphere

**Module:** `morphis.examples.quantum.grover_bloch_1q`

### Concept

The smallest possible Grover search: 1 qubit, 2 basis states, 1 marked item. The algorithm finds `|1>` with certainty in a single iteration. Because a single qubit's pure state is fully described by a point on the Bloch sphere, this example shows _every_ degree of freedom -- no information is projected away.

### Circuit

```
|0>  ──  H  ──  Z  ──  H  ──  measure
```

Three gates, each a pi rotation on the Bloch sphere:

| Gate | Rotation axis | Bivector | Effect |
|------|--------------|----------|--------|
| H | `(x + z) / sqrt(2)` | `e_2 ^ (e_3 - e_1)` | `\|0> -> \|+>` (north pole to equator) |
| Z (oracle) | `z` | `e_1 ^ e_2` | `\|+> -> \|->` (phase flip on equator) |
| H (diffusion) | `(x + z) / sqrt(2)` | `e_2 ^ (e_3 - e_1)` | `\|-> -> \|1>` (equator to south pole) |

### Bloch Sphere Coordinates

A single-qubit state `|psi> = alpha |0> + beta |1>` maps to:

```
x = 2 Re(alpha* beta)
y = 2 Im(alpha* beta)
z = |alpha|^2 - |beta|^2
```

Key states:

| State | (x, y, z) |
|-------|-----------|
| `\|0>` | (0, 0, +1) -- north pole |
| `\|1>` | (0, 0, -1) -- south pole |
| `\|+>` | (+1, 0, 0) -- equator +x |
| `\|->` | (-1, 0, 0) -- equator -x |

### Geometric Algebra

Gates are applied as rotors via the sandwich product. A rotation by angle `theta` in the plane spanned by bivector `B` is:

```
R = exp(-B theta / 2) = cos(theta/2) - B sin(theta/2)
```

The state frame transforms as `F' = R F R_dagger`. All three gates here use `theta = pi`.

### Visualization

- Translucent wireframe sphere (steel grey, 15% opacity)
- State vector shown as a morphis `Frame` (red arrow)
- Reference axes: z-axis (green, `|0>` / `|1>`) and x-axis (red, `|+>` / `|->`)
- Camera at `(3, -2, 2)`, focal point at origin

### Run

```bash
uv run python -m morphis.examples.quantum.grover_bloch_1q
```

---

## Grover's Search -- Six-Qubit Scheduling Oracle

**Module:** `morphis.examples.quantum.grover_bloch_6q`

### Concept

Extends the Bloch sphere view to 6 qubits by showing six spheres side by side. Each sphere displays one qubit's local state during a single Grover step. The oracle marks valid work schedules for "Bob," and the visualization shows which qubits receive X-gate flips to implement the oracle.

### Problem

Six qubits encode six half-day shifts: `q0` = Mon AM, `q1` = Mon PM, `q2` = Tue AM, `q3` = Tue PM, `q4` = Wed AM, `q5` = Wed PM. The target state is `|110000>` (Bob works Monday only). The oracle flips zero-bits (`q2`--`q5`) with X gates before a multi-controlled phase flip, then un-flips them.

### Circuit (4 phases)

| Phase | Gates | Purpose |
|-------|-------|---------|
| 1 | H on all 6 qubits | Create uniform superposition |
| 2 | X on q2, q3, q4, q5 | Prepare oracle (flip zero-bits of target) |
| 3 | X on q2, q3, q4, q5 | Uncompute oracle |
| 4 | H on all 6 qubits | Diffusion operator (first layer) |

### Gate Bivectors

| Gate | Bivector | Rotation |
|------|----------|----------|
| H | `e_2 ^ (e_3 - e_1)` | pi around `(x+z)/sqrt(2)` |
| X | `e_2 ^ e_3` | pi around x-axis |
| Z | `e_1 ^ e_2` | pi around z-axis |

### Visualization

- Six Bloch spheres in a row, spaced 1.8 units apart
- Each sphere: wireframe surface, state arrow (red), z-axis (green), x-axis (red)
- Active qubits highlighted during their gate (gold flash)
- Labels below each sphere: `q0: Mon AM`, etc.
- Camera at `(0, -8, 6)` for wide view

### Run

```bash
uv run python -m morphis.examples.quantum.grover_bloch_6q
```

---

## Grover's Search -- Hypercube Amplitude

**Module:** `morphis.examples.quantum.grover_hypercube`

### Concept

Shows the _global_ amplitude picture that the per-qubit Bloch view misses. All 64 basis states are vertices of a 6-dimensional hypercube projected into 3D. Vertex sphere size encodes amplitude; valid (marked) states are green, invalid states are grey. One Grover iteration makes valid vertices swell and invalid vertices shrink.

### Problem (same as `grover_bloch_6q`)

Bob's schedule: 6 shifts, constraints = at least 2 shifts worked + no consecutive-day work. This yields `M = 12` valid schedules out of `N = 64`.

### Grover Amplitude Formula

Define `theta = arcsin(sqrt(M / N))`. After `k` iterations of the Grover operator `G = D O` (diffusion `D`, oracle `O`):

```
amplitude_marked   =  sin((2k + 1) theta) / sqrt(M)
amplitude_unmarked =  cos((2k + 1) theta) / sqrt(N - M)
```

For `M = 12`, `N = 64`:

```
theta = arcsin(sqrt(12/64)) ~ 0.443 rad (25.4 deg)
k_opt = 1
```

After 1 iteration: `P(valid) ~ 0.908`, `P(invalid) ~ 0.092`.

Between the oracle and diffusion within an iteration, the oracle inverts the sign of marked amplitudes:

```
amplitude_marked_after_oracle   = -sin(2k theta) / sqrt(M)
amplitude_unmarked_after_oracle =  cos(2k theta) / sqrt(N - M)
```

### 6D to 3D Projection

Each qubit contributes a 3D axis. State `i` (6-bit binary) maps to:

```
position = sum over j: bit_j(i) * axis_j * scale
```

The projection axes are chosen for visual separation:

| Qubit | Axis |
|-------|------|
| q0 (Mon AM) | (1, 0, 0) |
| q1 (Mon PM) | (0.7, 0.7, 0) |
| q2 (Tue AM) | (0, 1, 0) |
| q3 (Tue PM) | (-0.5, 0.7, 0.5) |
| q4 (Wed AM) | (-0.7, 0, 0.7) |
| q5 (Wed PM) | (-0.3, -0.5, 1) |

Scale factor: 0.5. This produces a 3D point cloud where vertices are clustered but distinguishable.

### Visualization

- 64 vertex spheres (low-res, 8x6 vertices each)
- Valid states: green, opacity 0.9; invalid: grey, opacity 0.4
- Sphere radius: `R_base + |amplitude| * R_scale` (base 0.015, scale 0.12)
- 192 hypercube edges (pairs of states differing by 1 bit), drawn as thin quad-strips
- Animation: oracle phase (amplitudes flip) then diffusion phase (amplitudes redistribute)
- Console reports: `P(valid)`, `P(invalid)`, Grover angle `theta`

### Run

```bash
uv run python -m morphis.examples.quantum.grover_hypercube
```

---

## Entanglement -- Cube (3 Qubits)

**Module:** `morphis.examples.quantum.entanglement_cube`

### Concept

A 3-qubit system has 8 basis states, naturally mapped to the corners of a cube. This example animates a GHZ round trip `|000> -> GHZ -> |000>` and offers two complementary views: the _amplitude cube_ (vertex sizes) and the _state-point dive_ (a single point plunging into the cube's interior).

### 3D Embedding

Each basis state `|q0 q1 q2>` maps to a cube vertex:

```
x = (+1 if q0=0, -1 if q0=1) * S
y = (+1 if q1=0, -1 if q1=1) * S
z = (+1 if q2=0, -1 if q2=1) * S
```

where `S = 0.6` is the scale factor. Equivalently, for a general state `|psi>`, the expectation-value embedding is:

```
X = <Z_1> * S = (P(q0=0) - P(q0=1)) * S
Y = <Z_2> * S = (P(q1=0) - P(q1=1)) * S
Z = <Z_3> * S = (P(q2=0) - P(q2=1)) * S
```

Key insight: **separable states live on the cube surface; entangled states are pulled toward the interior.** The maximally entangled GHZ state `(|000> + |111>) / sqrt(2)` maps to the origin `(0, 0, 0)` -- the cube's center.

### Circuit (GHZ round trip)

```
|000>  --  H(q0)  --  CNOT(q0,q1)  --  CNOT(q1,q2)  --  GHZ
                                                          |
|000>  <-  H(q0)  <-  CNOT(q0,q1)  <-  CNOT(q1,q2)  --+
```

| Gate | Matrix | Type |
|------|--------|------|
| `H(q0)` | `H (x) I (x) I` | Local |
| `CNOT(q0,q1)` | `\|0><0\| (x) I (x) I + \|1><1\| (x) X (x) I` | Entangling |
| `CNOT(q1,q2)` | `I (x) \|0><0\| (x) I + I (x) \|1><1\| (x) X` | Entangling |

The second half reverses these gates (CNOT and H are self-inverse).

### Entanglement Measure

Linear entropy of the reduced density matrix of qubit 0:

```
S_L = 2 (1 - Tr(rho_1^2))
```

where `rho_1 = Tr_{2,3}(|psi><psi|)`. This ranges from 0 (separable) to 1 (maximally entangled with respect to that partition).

### Trajectory Computation

For smooth gate animation, the trajectory through 3D space is computed via eigendecomposition of the gate matrix:

```
U = V D V^{-1}
|psi(t)> = V D^t V^{-1} |psi(0)>     for t in [0, 1]
```

This traces a smooth curve from the pre-gate state to the post-gate state. SVD of the trajectory points yields a best-fit plane, whose normal orients the gate disc.

### Mode 1: Amplitude Cube (`--amp`, default)

- 8 vertex spheres, radius proportional to `|amplitude|`
- During the GHZ build-up, amplitude spreads from `|000>` to `|000>` and `|111>` equally
- Green/red disc appears during each gate to indicate local vs. entangling

### Mode 2: State-Point Dive (`--dive`)

- Single blue sphere tracks the expectation-value position
- Dives from the `|000>` corner to the cube center as entanglement grows
- Small grey spheres mark the 8 vertices for reference
- Trail mesh shows the full trajectory
- Console reports linear entropy at each gate step

### Run

```bash
uv run python -m morphis.examples.quantum.entanglement_cube          # amplitude mode
uv run python -m morphis.examples.quantum.entanglement_cube --dive   # state-point dive
```

---

## Entanglement -- Hypercube (2 Qubits)

**Module:** `morphis.examples.quantum.entanglement_hypercube`

### Concept

A 2-qubit system has 4 basis states at the corners of a square. The third dimension (y-axis) encodes entanglement: separable states sit on a flat membrane at `y = 0`; entangled states float above it. This makes entanglement directly visible as _height_.

### 3D Embedding (Concurrence Map)

```
X = <Z_1> * S = (P(q1=0) - P(q1=1)) * S
Z = <Z_2> * S = (P(q2=0) - P(q2=1)) * S
Y = C(|psi>) * S
```

where concurrence `C` for a 2-qubit pure state `|psi> = a|00> + b|01> + g|10> + d|11>` is:

```
C = 2 |a d - b g|
```

This ranges from 0 (product state) to 1 (maximally entangled). The four vertex positions:

| State | (X, Z) | On membrane |
|-------|--------|-------------|
| `\|00>` | (+S, +S) | Always y=0 |
| `\|01>` | (+S, -S) | Always y=0 |
| `\|10>` | (-S, +S) | Always y=0 |
| `\|11>` | (-S, -S) | Always y=0 |

### Quantum Gates

```
HI   = H (x) I     -- Hadamard on qubit 1
IH   = I (x) H     -- Hadamard on qubit 2
CNOT = |0><0| (x) I + |1><1| (x) X
CRy(theta) = |0><0| (x) I + |1><1| (x) Ry(theta)
```

where `Ry(theta) = [[cos(theta/2), -sin(theta/2)], [sin(theta/2), cos(theta/2)]]`.

### Mode 1: Bell Round Trip (`--bell`, default)

```
|00>  --  H(x)I  --  CNOT  --  Bell state  --  CNOT  --  H(x)I  --  |00>
```

The state point starts at the `|00>` corner on the membrane, moves along the membrane to `|+0>`, then lifts off to the Bell state `(|00> + |11>) / sqrt(2)` (maximum height), and returns.

### Mode 2: CRy Sweep (`--sweep`)

Starting from `|+0> = (|00> + |10>) / sqrt(2)`, continuously apply `CRy(theta)` as `theta` sweeps from `0` to `2 pi`:

```
C(theta) = |sin(theta / 2)|
```

The state traces a parabolic arc above the membrane, peaking at `theta = pi` (Bell state, `C = 1`) and returning to the membrane at `theta = 0` and `theta = 2 pi`.

### Gate Plane Classification

SVD fits a plane to each gate trajectory. The plane normal's alignment with the y-axis (entanglement axis) determines coloring:

```
alignment = |normal . y_hat|
is_entangling = alignment < 0.8
```

Local gates (H) rotate within the membrane plane; entangling gates (CNOT) rotate out of it.

### Visualization

- 4 vertex spheres (small, grey) at square corners
- Translucent green membrane on the `y = 0` plane (separable region)
- Blue state sphere tracking the current position
- Trail mesh showing trajectory history
- Green/red disc during gate application
- Camera at `(2.8, 2.2, 2.8)`

### Run

```bash
uv run python -m morphis.examples.quantum.entanglement_hypercube           # Bell round trip
uv run python -m morphis.examples.quantum.entanglement_hypercube --sweep   # continuous CRy sweep
```

---

## Entanglement -- Toroid (2 Qubits)

**Module:** `morphis.examples.quantum.entanglement_toroid`

### Concept

Implements the geometric state-space model from Bley, Neilson & Castaneda (arXiv:2212.03448). While the hypercube example encodes entanglement as vertical height above a flat membrane, the toroid embeds the *full* reduced state-space geometry: each qubit's Bloch circle angle maps to one of the torus's two angular coordinates, and entanglement maps to radial depth within the annular volume.

### Toroidal Embedding

For a 2-qubit state `|ψ⟩ = α|00⟩ + β|01⟩ + γ|10⟩ + δ|11⟩`:

```
θ₁ = arccos(2·P(q1=0) - 1)   →  angle around tube cross-section
θ₂ = arccos(2·P(q2=0) - 1)   →  angle around torus major axis
s  = Re(αδ* - βγ*)            →  radial depth in annular volume
```

The key identity from the paper: `r² + |s|² = (½)²` links constituent qubit purity (`r`) with entanglement (`|s|`).

### Toroid Structure

The annular toroid has three concentric shells:

| Shell | Tube radius | s value | States |
|-------|-------------|---------|--------|
| Outer surface (blue) | `R_outer = 0.45` | `s = +½` | Maximally entangled |
| Separable shell (green) | `R_sep = 0.285` | `s = 0` | Product states |
| Inner surface (red) | `R_inner = 0.12` | `s = -½` | Maximally entangled |

### Torus Knots

Maximally entangled states don't map to single points but to closed loops — (1,1) torus knots that wind once around both angular directions. A magenta knot on the outer surface shows where Bell states live.

### Quantum Gates

```
HI   = H ⊗ I     -- Hadamard on qubit 1
CNOT = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ X
CRy(θ) = |0⟩⟨0| ⊗ I + |1⟩⟨1| ⊗ Ry(θ)
```

### Mode 1: Bell Round Trip (`--bell`, default)

```
|00⟩  --  H⊗I  --  CNOT  --  Bell state  --  CNOT  --  H⊗I  --  |00⟩
```

The state sphere starts on the separable shell (s = 0), slides along it during H⊗I, then lifts off and spirals outward through the annular volume to the outer surface (s = +½) during CNOT. The return journey reverses this path.

### Mode 2: CRy Sweep (`--sweep`)

Starting from `|+0⟩`, continuously apply `CRy(θ)` as `θ` sweeps `0 → 2π`. The concurrence traces `|sin(θ/2)|`, and the state sphere loops through the toroid volume, touching the maximally entangled outer surface at `θ = π` (Bell state).

### Visualization

- Three translucent torus shells (outer blue, separable green, inner red)
- Magenta torus knot on outer surface marking maximally entangled states
- Gold state sphere tracking current position
- Green/red disc during gate application (local vs. entangling)
- Trail mesh showing trajectory history
- Camera at `(3.2, -2.2, 2.5)`

### Run

```bash
uv run python -m morphis.examples.quantum.entanglement_toroid           # Bell round trip
uv run python -m morphis.examples.quantum.entanglement_toroid --sweep   # continuous CRy sweep
```

---

## Quantum Phase Estimation -- Cube

**Module:** `morphis.examples.quantum.qpe_cube`

### Concept

QPE estimates the eigenvalue phase `phi` of a unitary `U` by encoding it into the amplitudes of a counting register. With 3 counting qubits, the register has 8 states -- a cube. This example extends the amplitude-cube view with **phase coloring** (HSV hue wheel), a **probability centroid**, **gate discs**, and a **centroid trail**, showing the full QPE story:

1. Hadamards spread amplitude (spheres grow)
2. CU gates rotate phases (colors shift, red discs flash)
3. IQFT concentrates amplitude on the answer vertex (one sphere dominates, centroid migrates to corner)

### QPE Algorithm

Given `U |u> = e^{2 pi i phi} |u>`, QPE produces an _n_-bit estimate of `phi`.

**Setup:** 3 counting qubits `q0, q1, q2` initialized to `|0>`, plus eigenstate qubit `q3 = |1>` (since `U = diag(1, e^{2 pi i phi})` and `|1>` is the eigenvector). Total: 4 qubits, 16 states, but only the 8 states with `q3 = |1>` carry amplitude.

**Phase 1 -- Hadamard layer:**

```
H on q0, q1, q2
```

Creates uniform superposition over counting register: each of 8 active states has amplitude `1 / sqrt(8)`.

**Phase 2 -- Controlled-U kicks:**

| Gate | Control | Phase applied |
|------|---------|---------------|
| CU^4 | q0 | `4 * 2 pi phi` |
| CU^2 | q1 | `2 * 2 pi phi` |
| CU^1 | q2 | `1 * 2 pi phi` |

Each CU applies `e^{i * power * 2 pi phi}` to states where both the control qubit and `q3` are `|1>`. Magnitudes are unchanged; only phases rotate.

**Phase 3 -- Inverse QFT:**

```
SWAP q0 <-> q2
H on q2
CR2_dagger on (q1, q2)
H on q1
CR3_dagger on (q0, q2)
CR2_dagger on (q0, q1)
H on q0
```

The IQFT converts the phase-encoded amplitudes into a peaked distribution. For exact phases (`phi = k/8`), a single vertex gets all the amplitude. For non-exact phases, spectral leakage distributes amplitude across multiple vertices.

### Phase-to-Color Mapping

Complex amplitude `a = |a| e^{i theta}` maps to color via HSV:

```
hue        = (theta + pi) / (2 pi)     in [0, 1]
saturation = 0.85
value      = 0.95
```

| Phase angle | Approximate color |
|-------------|-------------------|
| `0` (real positive) | Green-cyan |
| `pi/2` | Blue-violet |
| `pi` or `-pi` (real negative) | Red |
| `-pi/2` | Yellow-orange |

Zero-amplitude states (`|a| < 1e-6`) are shown in grey `(0.4, 0.4, 0.45)` since phase is undefined.

### Probability Centroid

```
centroid = sum_k  P_k * position_k  /  sum_k P_k
```

where `P_k = |a_k|^2`. This tracks where the "center of mass" of the probability distribution sits:

- After Hadamards: centroid at cube center `(0, 0, 0)` (uniform distribution)
- After CU kicks: centroid stays at center (phases change, probabilities don't)
- After IQFT: centroid migrates toward the answer vertex

### Gate Disc Classification

| Gate type | Color | Disc normal |
|-----------|-------|-------------|
| H on q0 | Green (local) | x-axis `(1, 0, 0)` |
| H on q1 | Green (local) | y-axis `(0, 1, 0)` |
| H on q2 | Green (local) | z-axis `(0, 0, 1)` |
| CU, CR, SWAP | Red (entangling) | Diagonal `(1, 1, 1) / sqrt(3)` |

### Phase Examples

**Exact (`--exact`, default): `phi = 1/4`**

The ideal QPE answer is `k = 2` (binary `010`), corresponding to vertex `|010>`. After IQFT, this vertex captures 100% of the amplitude.

**Leaky (`--leaky`): `phi = 1/3`**

`1/3` is not exactly representable in 3 bits, causing spectral leakage. Multiple vertices retain significant amplitude, and the centroid settles between them rather than reaching a corner.

### Animation Modes

**Gate-by-gate (default):** Each of the ~13 gates animated individually (0.8s per amplitude gate, 0.8s breathing pulse per phase gate).

**Phase-by-phase (`--phase`):** Three smooth transitions:

| Phase | Snapshots | Duration |
|-------|-----------|----------|
| Hadamard layer | 0 -> 3 | 3.0s |
| CU kicks | 3 -> 6 | 0.8s (breathing) |
| IQFT | 6 -> end | 3.0s |

### Visualization

- 8 vertex spheres with dynamic radius and HSV phase color
- Blue centroid sphere (radius 0.05) tracking probability mass
- Phase legend: 5 colored spheres at `x = -1.2` for angles `-pi` to `pi`
- Green/red gate discs during transitions
- Centroid trail (blue-grey) growing incrementally
- 12 cube edges (thin quad-strips)
- Vertex labels: `|000>` through `|111>`

### Run

```bash
uv run python -m morphis.examples.quantum.qpe_cube                    # exact, gate-by-gate
uv run python -m morphis.examples.quantum.qpe_cube --leaky            # spectral leakage
uv run python -m morphis.examples.quantum.qpe_cube --both             # exact then leaky
uv run python -m morphis.examples.quantum.qpe_cube --phase            # faster phase-by-phase
uv run python -m morphis.examples.quantum.qpe_cube --leaky --phase    # both flags
```

---

## Summary

| Example | Module | Qubits | Algorithm | Geometry | Modes |
|---------|--------|--------|-----------|----------|-------|
| Grover Bloch 1Q | `grover_bloch_1q` | 1 | Grover | Bloch sphere | -- |
| Grover Bloch 6Q | `grover_bloch_6q` | 6 | Grover | 6 Bloch spheres | -- |
| Grover Hypercube | `grover_hypercube` | 6 | Grover | 6D -> 3D projection | -- |
| Entanglement Cube | `entanglement_cube` | 3 | GHZ | 3D cube | `--amp`, `--dive` |
| Entanglement Hypercube | `entanglement_hypercube` | 2 | Bell | 2D square + height | `--bell`, `--sweep` |
| Entanglement Toroid | `entanglement_toroid` | 2 | Bell | Annular toroid | `--bell`, `--sweep` |
| QPE Cube | `qpe_cube` | 4 | QPE | 3D cube + phase color | `--exact`, `--leaky`, `--both`, `--phase` |
