"""
Shared geometry primitives for quantum circuit visualizations.

Provides reusable mesh builders for spheres, edges, trails, and discs
used across all quantum visualization examples.
"""

from numpy import array, cos, linspace, pi, sin, sqrt, zeros

from morphis.elements import euclidean_metric
from morphis.elements.surface import Surface
from morphis.elements.vector import Vector


def create_sphere(center, radius, n_phi=12, n_theta=8):
    """
    Create a UV sphere Surface at the given center.

    Args:
        center: (x, y, z) position.
        radius: Sphere radius.
        n_phi: Longitudinal segments.
        n_theta: Latitudinal segments.

    Returns:
        Surface mesh for the sphere.
    """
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


def update_sphere(surface, center, radius, n_phi=12, n_theta=8):
    """
    Update sphere vertices in-place to new center and radius.

    Must use the same n_phi, n_theta as the original create_sphere call.
    """
    idx = 0
    for i in range(n_theta + 1):
        theta = pi * i / n_theta
        for j in range(n_phi):
            phi = 2 * pi * j / n_phi
            surface.vertices.data[idx, 0] = center[0] + radius * sin(theta) * cos(phi)
            surface.vertices.data[idx, 1] = center[1] + radius * sin(theta) * sin(phi)
            surface.vertices.data[idx, 2] = center[2] + radius * cos(theta)
            idx += 1


def create_edge_mesh(positions, edges, width=0.006):
    """
    Create thin quad-strip edges connecting vertices.

    Each edge is a flat rectangular strip perpendicular to the edge direction.

    Args:
        positions: List of (x, y, z) vertex positions.
        edges: List of (i, j) index pairs.
        width: Visual width of the edge strips.

    Returns:
        Surface mesh for all edges.
    """
    all_verts = []
    all_faces = []
    vert_offset = 0

    for i, j in edges:
        p0 = array(positions[i])
        p1 = array(positions[j])

        direction = p1 - p0
        length = sqrt(direction @ direction)
        if length < 1e-10:
            continue

        if abs(direction[0]) < abs(direction[1]):
            perp = array([1.0, 0.0, 0.0])
        else:
            perp = array([0.0, 1.0, 0.0])

        cross = array([
            direction[1] * perp[2] - direction[2] * perp[1],
            direction[2] * perp[0] - direction[0] * perp[2],
            direction[0] * perp[1] - direction[1] * perp[0],
        ])
        cross_len = sqrt(cross @ cross)
        if cross_len < 1e-10:
            continue
        cross = cross / cross_len * width

        v0 = p0 - cross
        v1 = p0 + cross
        v2 = p1 + cross
        v3 = p1 - cross

        all_verts.extend([v0, v1, v2, v3])
        all_faces.extend([3, vert_offset, vert_offset + 1, vert_offset + 2])
        all_faces.extend([3, vert_offset, vert_offset + 2, vert_offset + 3])
        vert_offset += 4

    if not all_verts:
        return _empty_surface()

    g = euclidean_metric(3)
    vertices = Vector(array(all_verts, dtype=float), grade=1, metric=g)
    faces = array(all_faces, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def create_trail_mesh(points, width=0.006):
    """
    Create a thin quad-strip through sequential 3D points.

    Used for trajectory trails and torus knot curves.

    Args:
        points: Array or list of (x, y, z) positions.
        width: Visual width of the trail strip.

    Returns:
        Surface mesh for the trail.
    """
    if len(points) < 2:
        return _empty_surface()

    all_verts = []
    all_faces = []
    vert_offset = 0

    up = array([0.0, 1.0, 0.0])

    for i in range(len(points) - 1):
        p0 = array(points[i])
        p1 = array(points[i + 1])
        direction = p1 - p0
        d_len = sqrt(direction @ direction)
        if d_len < 1e-10:
            continue

        cross = array([
            direction[1] * up[2] - direction[2] * up[1],
            direction[2] * up[0] - direction[0] * up[2],
            direction[0] * up[1] - direction[1] * up[0],
        ])
        c_len = sqrt(cross @ cross)
        if c_len < 1e-10:
            alt = array([1.0, 0.0, 0.0])
            cross = array([
                direction[1] * alt[2] - direction[2] * alt[1],
                direction[2] * alt[0] - direction[0] * alt[2],
                direction[0] * alt[1] - direction[1] * alt[0],
            ])
            c_len = sqrt(cross @ cross)
            if c_len < 1e-10:
                continue
        cross = cross / c_len * width

        v0 = p0 - cross
        v1 = p0 + cross
        v2 = p1 + cross
        v3 = p1 - cross

        all_verts.extend([v0, v1, v2, v3])
        all_faces.extend([3, vert_offset, vert_offset + 1, vert_offset + 2])
        all_faces.extend([3, vert_offset, vert_offset + 2, vert_offset + 3])
        vert_offset += 4

    if not all_verts:
        return _empty_surface()

    g = euclidean_metric(3)
    vertices = Vector(array(all_verts, dtype=float), grade=1, metric=g)
    faces = array(all_faces, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def create_disc_mesh(center, normal, radius, n_segments=32):
    """
    Create a flat circular disc oriented perpendicular to a normal vector.

    Used as gate indicator discs (green = local, red = entangling).

    Args:
        center: (x, y, z) disc center.
        normal: Normal vector to the disc plane.
        radius: Disc radius.
        n_segments: Number of triangular segments.

    Returns:
        Surface mesh for the disc.
    """
    normal = array(normal, dtype=float)
    norm = sqrt(normal @ normal)
    if norm < 1e-10:
        normal = array([0.0, 1.0, 0.0])
    else:
        normal = normal / norm

    if abs(normal[0]) < abs(normal[1]):
        u = array([1.0, 0.0, 0.0])
    else:
        u = array([0.0, 1.0, 0.0])

    # Gram-Schmidt orthogonalization
    u = u - (u @ normal) * normal
    u = u / sqrt(u @ u)
    v = array([
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    ])

    center = array(center, dtype=float)

    verts = [center.tolist()]
    for i in range(n_segments):
        angle = 2 * pi * i / n_segments
        pt = center + radius * (cos(angle) * u + sin(angle) * v)
        verts.append(pt.tolist())

    verts = array(verts, dtype=float)

    face_list = []
    for i in range(n_segments):
        i_curr = i + 1
        i_next_idx = (i + 1) % n_segments + 1
        face_list.extend([3, 0, i_curr, i_next_idx])

    g = euclidean_metric(3)
    vertices = Vector(verts, grade=1, metric=g)
    faces = array(face_list, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def create_heightfield(x_range, y_range, nx=64, ny=64, heights=None):
    """
    Create a deformable 2D grid Surface for height-field visualizations.

    The grid lies in the XY plane with Z = heights. Vertices are ordered
    row-major: vertex (ix, iy) is at index ``iy * nx + ix``.

    Args:
        x_range: Tuple (x_min, x_max).
        y_range: Tuple (y_min, y_max).
        nx: Grid points in X.
        ny: Grid points in Y.
        heights: Optional 2D array (ny, nx) of initial Z values.
                 Defaults to zero everywhere.

    Returns:
        Surface mesh for the height field.
    """
    xs = linspace(x_range[0], x_range[1], nx)
    ys = linspace(y_range[0], y_range[1], ny)

    if heights is None:
        heights = zeros((ny, nx))

    verts = []
    for iy in range(ny):
        for ix in range(nx):
            verts.append([xs[ix], ys[iy], float(heights[iy, ix])])

    verts = array(verts, dtype=float)

    face_list = []
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            v0 = iy * nx + ix
            v1 = iy * nx + ix + 1
            v2 = (iy + 1) * nx + ix
            v3 = (iy + 1) * nx + ix + 1
            face_list.extend([3, v0, v1, v2])
            face_list.extend([3, v1, v3, v2])

    g = euclidean_metric(3)
    vertices = Vector(verts, grade=1, metric=g)
    faces = array(face_list, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def update_heightfield(surface, heights, nx, ny):
    """
    Update height-field Z values in-place.

    Must use the same nx, ny as the original create_heightfield call.

    Args:
        surface: The Surface created by create_heightfield.
        heights: 2D array (ny, nx) of new Z values.
        nx: Grid points in X.
        ny: Grid points in Y.
    """
    for iy in range(ny):
        for ix in range(nx):
            idx = iy * nx + ix
            surface.vertices.data[idx, 2] = heights[iy, ix]


def create_ribbon(spine_points, width=0.02, twist_angles=None):
    """
    Create a twisted ribbon Surface along a 3D spine curve.

    Each segment of the ribbon is a quad whose orientation rotates
    by the twist angle. Used for Hopf fibration visualization where
    twist encodes phase.

    Args:
        spine_points: Array of (N, 3) spine positions.
        width: Half-width of the ribbon.
        twist_angles: Array of N twist angles in radians.
                      Defaults to zero (flat ribbon).

    Returns:
        Surface mesh for the ribbon.
    """
    spine = array(spine_points, dtype=float)
    n = len(spine)
    if n < 2:
        return _empty_surface()

    if twist_angles is None:
        twist_angles = zeros(n)

    # Compute a consistent reference frame along the spine
    # using the Frenet-like approach with a fixed "up" reference
    up_ref = array([0.0, 0.0, 1.0])

    all_verts = []
    for i in range(n):
        # Tangent vector
        if i == 0:
            tangent = spine[1] - spine[0]
        elif i == n - 1:
            tangent = spine[-1] - spine[-2]
        else:
            tangent = spine[i + 1] - spine[i - 1]

        t_len = sqrt(tangent @ tangent)
        if t_len < 1e-10:
            tangent = array([1.0, 0.0, 0.0])
        else:
            tangent = tangent / t_len

        # Normal (perpendicular to tangent, in plane with up_ref)
        normal = up_ref - (up_ref @ tangent) * tangent
        n_len = sqrt(normal @ normal)
        if n_len < 1e-10:
            # Tangent is parallel to up — use alternative
            alt = array([1.0, 0.0, 0.0])
            normal = alt - (alt @ tangent) * tangent
            n_len = sqrt(normal @ normal)
            if n_len < 1e-10:
                normal = array([0.0, 1.0, 0.0])
            else:
                normal = normal / n_len
        else:
            normal = normal / n_len

        # Binormal
        binormal = array([
            tangent[1] * normal[2] - tangent[2] * normal[1],
            tangent[2] * normal[0] - tangent[0] * normal[2],
            tangent[0] * normal[1] - tangent[1] * normal[0],
        ])

        # Apply twist
        angle = twist_angles[i]
        offset = width * (cos(angle) * normal + sin(angle) * binormal)

        all_verts.append(spine[i] + offset)
        all_verts.append(spine[i] - offset)

    all_verts = array(all_verts, dtype=float)

    # Build quads between consecutive pairs
    face_list = []
    for i in range(n - 1):
        v0 = 2 * i  # left at i
        v1 = 2 * i + 1  # right at i
        v2 = 2 * (i + 1)  # left at i+1
        v3 = 2 * (i + 1) + 1  # right at i+1
        face_list.extend([3, v0, v2, v1])
        face_list.extend([3, v1, v2, v3])

    g = euclidean_metric(3)
    vertices = Vector(all_verts, grade=1, metric=g)
    faces = array(face_list, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def create_bar_chart_3d(positions, heights, bar_width=0.05):
    """
    Create a 3D bar chart as rectangular prisms.

    Each bar is a box from z=0 to z=height at the given (x, y) position.
    Used by spectral/QFT visualizations.

    Args:
        positions: List of (x, y) positions for each bar.
        heights: List/array of bar heights.
        bar_width: Half-width of each bar.

    Returns:
        Surface mesh for all bars.
    """
    all_verts = []
    all_faces = []
    vert_offset = 0

    hw = bar_width

    for (px, py), h in zip(positions, heights, strict=False):
        h = float(h)
        # 8 vertices of a box
        box = [
            [px - hw, py - hw, 0.0],
            [px + hw, py - hw, 0.0],
            [px + hw, py + hw, 0.0],
            [px - hw, py + hw, 0.0],
            [px - hw, py - hw, h],
            [px + hw, py - hw, h],
            [px + hw, py + hw, h],
            [px - hw, py + hw, h],
        ]
        all_verts.extend(box)

        o = vert_offset
        # 6 faces × 2 triangles each
        box_faces = [
            # bottom
            3,
            o + 0,
            o + 2,
            o + 1,
            3,
            o + 0,
            o + 3,
            o + 2,
            # top
            3,
            o + 4,
            o + 5,
            o + 6,
            3,
            o + 4,
            o + 6,
            o + 7,
            # front
            3,
            o + 0,
            o + 1,
            o + 5,
            3,
            o + 0,
            o + 5,
            o + 4,
            # back
            3,
            o + 2,
            o + 3,
            o + 7,
            3,
            o + 2,
            o + 7,
            o + 6,
            # left
            3,
            o + 0,
            o + 4,
            o + 7,
            3,
            o + 0,
            o + 7,
            o + 3,
            # right
            3,
            o + 1,
            o + 2,
            o + 6,
            3,
            o + 1,
            o + 6,
            o + 5,
        ]
        all_faces.extend(box_faces)
        vert_offset += 8

    if not all_verts:
        return _empty_surface()

    g = euclidean_metric(3)
    vertices = Vector(array(all_verts, dtype=float), grade=1, metric=g)
    faces = array(all_faces, dtype=int)
    return Surface(vertices=vertices, faces=faces)


def _empty_surface():
    """Return a minimal degenerate surface (used as fallback)."""
    g = euclidean_metric(3)
    v = Vector(array([[0, 0, 0]] * 3, dtype=float), grade=1, metric=g)
    return Surface(vertices=v, faces=array([3, 0, 1, 2], dtype=int))
