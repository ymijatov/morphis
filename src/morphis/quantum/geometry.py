"""
Shared geometry primitives for quantum circuit visualizations.

Provides reusable mesh builders for spheres, edges, trails, and discs
used across all quantum visualization examples.
"""

from numpy import array, cos, pi, sin, sqrt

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


def _empty_surface():
    """Return a minimal degenerate surface (used as fallback)."""
    g = euclidean_metric(3)
    v = Vector(array([[0, 0, 0]] * 3, dtype=float), grade=1, metric=g)
    return Surface(vertices=v, faces=array([3, 0, 1, 2], dtype=int))
