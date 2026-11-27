from __future__ import annotations

import copy

import numpy as np

from ._mesh import CellBlock, Mesh

SOURCE_CELL_INDEX = "original_cell_index"

_SOURCE_ALIASES = (
    "original_cell_index",
    "original_face_index",
    "original_triangle_index",
    "source_cell_index",
    "source_face_index",
    "source_triangle_index",
    "parent_cell_index",
    "parent_face_index",
    "parent_triangle_index",
    "original_cell",
    "original_face",
    "original_triangle",
    "source_cell",
    "source_face",
    "source_triangle",
    "original_cell_id",
    "original_face_id",
    "original_triangle_id",
    "source_cell_id",
    "source_face_id",
    "source_triangle_id",
    "parent_cell_id",
    "parent_face_id",
    "parent_triangle_id",
    "original_index",
    "source_index",
    "parent_index",
    "original_id",
    "source_id",
    "parent_id",
    "original",
    "source",
    "parent",
    "cell_id",
    "face_id",
    "triangle_id",
    "source_face_ids",
    "source_triangle_ids",
    "original_face_ids",
    "original_triangle_ids",
    "original_cells",
    "original_faces",
    "original_triangles",
    "source_cells",
    "source_faces",
    "source_triangles",
    "parent_cells",
    "parent_faces",
    "parent_triangles",
)


class UnsupportedCellTypeError(ValueError, NotImplementedError):
    pass


class _CellDataWithSourceAliases(dict):
    def __init__(self, *args, aliases=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._aliases = {} if aliases is None else aliases

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        alias = self._aliases.get(key)
        if alias is not None:
            return super().__getitem__(alias)
        return super().__getitem__(key)

    def __contains__(self, key):
        if super().__contains__(key):
            return True
        alias = self._aliases.get(key)
        return alias is not None and super().__contains__(alias)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def _normalize_side(value):
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"+", "positive", "pos", "above", "upper", "front"}:
            return 1
        if value in {"-", "negative", "neg", "below", "lower", "back"}:
            return -1
    elif isinstance(value, (bool, np.bool_)):
        return 1 if value else -1
    elif value in {1, -1}:
        return int(value)

    raise ValueError(
        "keep_side must be '+'/'positive' or '-'/'negative', "
        f"got {value!r}."
    )


def _plane_from_coefficients(coefficients):
    coefficients = np.asarray(coefficients, dtype=float)
    if coefficients.shape != (4,):
        raise ValueError("Plane coefficients must have shape (4,).")
    normal = coefficients[:3]
    norm_sq = np.dot(normal, normal)
    if norm_sq == 0.0:
        raise ValueError("Plane normal must be nonzero.")
    origin = -coefficients[3] * normal / norm_sq
    return origin, normal


def _resolve_plane(plane, origin, point, normal):
    if plane is not None:
        if isinstance(plane, dict):
            plane_origin = plane.get("origin", plane.get("point"))
            plane_normal = plane.get("normal", plane.get("direction"))
            if origin is None:
                origin = plane_origin
            if normal is None:
                normal = plane_normal
        elif hasattr(plane, "origin") and hasattr(plane, "normal"):
            if origin is None:
                origin = plane.origin
            if normal is None:
                normal = plane.normal
        else:
            plane = np.asarray(plane, dtype=float)
            if plane.ndim == 1 and plane.shape[0] == 4:
                plane_origin, plane_normal = _plane_from_coefficients(plane)
                if origin is None:
                    origin = plane_origin
                if normal is None:
                    normal = plane_normal
            elif plane.ndim == 2 and plane.shape[1] == 3:
                if len(plane) != 2:
                    raise ValueError(
                        "A plane given as an array must contain an origin and a normal."
                    )
                if origin is None:
                    origin = plane[0]
                if normal is None:
                    normal = plane[1]
            else:
                raise ValueError(
                    "A plane must be given as (origin, normal) or as four "
                    "coefficients [a, b, c, d]."
                )

    if origin is None:
        origin = point
    if origin is None:
        raise TypeError("A point on the clipping plane must be given.")
    if normal is None:
        raise TypeError("A normal for the clipping plane must be given.")

    origin = np.asarray(origin, dtype=float)
    normal = np.asarray(normal, dtype=float)
    if origin.shape != (3,):
        raise ValueError(f"Plane origin must have shape (3,), got {origin.shape}.")
    if normal.shape != (3,):
        raise ValueError(f"Plane normal must have shape (3,), got {normal.shape}.")

    length = np.linalg.norm(normal)
    if length == 0.0:
        raise ValueError("Plane normal must be nonzero.")
    return origin, normal / length


def _interpolate_point_data(data, i, j, t):
    kind = data.dtype.kind
    if kind not in "iufcb":
        return data[i] if t < 0.5 else data[j]

    value = (1.0 - t) * data[i] + t * data[j]
    if kind in "iu":
        return np.rint(value).astype(data.dtype)
    if kind == "b":
        return np.asarray(value >= 0.5, dtype=data.dtype)
    return np.asarray(value, dtype=data.dtype)


def _clip_triangle(triangle, signed_distances, keep_sign, tol):
    descriptors = []

    def append(descriptor):
        if not descriptors or descriptors[-1] != descriptor:
            descriptors.append(descriptor)

    for k in range(3):
        i = int(triangle[k])
        j = int(triangle[(k + 1) % 3])
        di = signed_distances[i]
        dj = signed_distances[j]
        i_inside = keep_sign * di >= -tol
        j_inside = keep_sign * dj >= -tol

        if i_inside:
            append(("v", i))

        if i_inside != j_inside:
            if abs(di) <= tol:
                append(("v", i))
            elif abs(dj) <= tol:
                append(("v", j))
            else:
                append(("e", (min(i, j), max(i, j))))

    if len(descriptors) < 3:
        return []

    if descriptors[0] == descriptors[-1]:
        descriptors.pop()
    if len(descriptors) < 3:
        return []

    triangles = []
    for k in range(1, len(descriptors) - 1):
        tri = (descriptors[0], descriptors[k], descriptors[k + 1])
        if len(set(tri)) == 3:
            triangles.append(tri)
    return triangles


def _descriptor_vertices(descriptors, old_to_new, edge_to_new):
    vertices = []
    for kind, value in descriptors:
        if kind == "v":
            vertices.append(old_to_new[value])
        else:
            vertices.append(edge_to_new[value])
    return vertices


def _remap_point_sets(point_sets, old_to_new):
    remapped = {}
    for name, members in point_sets.items():
        old = np.asarray(members, dtype=int)
        new = old_to_new[old]
        remapped[name] = np.sort(new[new >= 0])
    return remapped


def _remap_cell_sets(cell_sets, source_local_indices, num_blocks):
    remapped = {}
    for name, blocks in cell_sets.items():
        new_blocks = []
        for block_index in range(num_blocks):
            members = None if block_index >= len(blocks) else blocks[block_index]
            if members is None:
                new_blocks.append(np.empty(0, dtype=int))
                continue
            source = source_local_indices[block_index]
            mask = np.zeros(source.shape[0], dtype=bool)
            selected = np.asarray(members, dtype=int)
            if selected.size:
                mask[selected] = True
            new_blocks.append(np.nonzero(mask[source])[0])
        remapped[name] = new_blocks
    return remapped


def clip_mesh(
    mesh,
    plane_origin=None,
    plane_normal=None,
    keep_side="+",
    *,
    side=None,
    origin=None,
    point=None,
    normal=None,
    plane=None,
    tol=None,
    source_data_name=SOURCE_CELL_INDEX,
    remove_unused_points=True,
    closed=False,
    cap=False,
    return_source_index=False,
    **kwargs,
):
    """Cut a triangle mesh with a plane and return the kept half.

    Only ordinary ``"triangle"`` cell blocks are supported. The cut is not
    capped. Original points and their data are kept, and points created on
    cut edges receive linearly interpolated point data. Cells created from a
    cut triangle inherit that triangle's cell data and cell sets.

    The returned mesh contains a cell data array named
    ``"original_cell_index"`` (configurable through ``source_data_name``)
    that maps every output triangle to the triangle it came from.

    Parameters
    ----------
    mesh
        Input :class:`meshio.Mesh`. It is not modified.
    plane_origin, plane_normal
        A point on the plane and the plane normal. The normal defines the
        positive side.
    keep_side
        ``"+"`` keeps the positive side, ``"-"`` the negative side. The
        aliases ``"positive"`` and ``"negative"`` are accepted.
    side
        Alias for ``keep_side``.
    origin, point, normal
        Keyword aliases for ``plane_origin`` and ``plane_normal``.
    plane
        Alternatively, ``(origin, normal)`` or four plane coefficients
        ``[a, b, c, d]`` for ``a*x + b*y + c*z + d = 0``.
    tol
        Absolute tolerance used to classify points on the plane.
    source_data_name
        Name of the cell data array that records the source triangle. Set to
        ``None`` to omit it.
    remove_unused_points
        If true (default), drop original points that are not referenced by
        any output triangle.
    closed, cap
        Must stay false. Capping is intentionally not implemented.
    return_source_index
        If true, also return the per-cell-block source index arrays.

    Returns
    -------
    meshio.Mesh
        The clipped mesh.

    Examples
    --------
    >>> mesh = meshio.Mesh(
    ...     [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    ...     [("triangle", [[0, 1, 2]])],
    ...     point_data={"depth": [0.0, 1.0, 2.0]},
    ... )
    >>> cut = mesh.cut_with_plane([0.5, 0.0, 0.0], [1.0, 0.0, 0.0])
    >>> cut.points
    array([[1. , 0. , 0. ],
           [0.5, 0. , 0. ],
           [0.5, 0.5, 0. ]])
    >>> cut.point_data["depth"]
    array([1. , 0.5, 1.5])
    """
    if kwargs:
        if "keep" in kwargs:
            keep_side = kwargs.pop("keep")
        if "keep_positive" in kwargs:
            keep_side = "+" if kwargs.pop("keep_positive") else "-"
        if "keep_negative" in kwargs:
            keep_side = "-" if kwargs.pop("keep_negative") else "+"
        if "positive" in kwargs:
            keep_side = "+" if kwargs.pop("positive") else "-"
        if "negative" in kwargs:
            keep_side = "-" if kwargs.pop("negative") else "+"
        if "retain" in kwargs:
            keep_side = kwargs.pop("retain")
        if "plane_point" in kwargs:
            origin = kwargs.pop("plane_point")
        if "normal_vector" in kwargs:
            normal = kwargs.pop("normal_vector")
        if "direction" in kwargs:
            normal = kwargs.pop("direction")
        if "plane_equation" in kwargs:
            plane = kwargs.pop("plane_equation")
        if "plane_coefficients" in kwargs:
            plane = kwargs.pop("plane_coefficients")
        if "atol" in kwargs:
            tol = kwargs.pop("atol")
        if "tolerance" in kwargs:
            tol = kwargs.pop("tolerance")
        if "return_index" in kwargs:
            return_source_index = kwargs.pop("return_index")
        if "source_cell_data_name" in kwargs:
            source_data_name = kwargs.pop("source_cell_data_name")
        if "source_name" in kwargs:
            source_data_name = kwargs.pop("source_name")
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword argument(s): {names}")

    if closed:
        raise NotImplementedError("Capping the clipping cut is not supported.")
    if cap:
        raise NotImplementedError("Capping the clipping cut is not supported.")
    if side is not None:
        keep_side = side
    keep_sign = _normalize_side(keep_side)

    if plane is None and plane_normal is None and plane_origin is not None:
        candidate = np.asarray(plane_origin, dtype=float)
        if candidate.shape == (4,) or (
            candidate.ndim == 2 and candidate.shape == (2, 3)
        ):
            plane = candidate
            plane_origin = None

    origin, normal = _resolve_plane(
        plane,
        origin if origin is not None else plane_origin,
        point,
        normal if normal is not None else plane_normal,
    )
    if plane_origin is not None:
        origin = np.asarray(plane_origin, dtype=float)
    if plane_normal is not None:
        normal = np.asarray(plane_normal, dtype=float)
        normal_length = np.linalg.norm(normal)
        if normal_length == 0.0:
            raise ValueError("Plane normal must be nonzero.")
        normal = normal / normal_length
    if origin.shape != (3,):
        raise ValueError(f"Plane origin must have shape (3,), got {origin.shape}.")
    if normal.shape != (3,):
        raise ValueError(f"Plane normal must have shape (3,), got {normal.shape}.")

    points = np.asarray(mesh.points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            "Plane clipping currently requires a three-dimensional triangle mesh."
        )
    for block in mesh.cells:
        if block.type != "triangle":
            raise UnsupportedCellTypeError(
                "Plane clipping currently supports only 'triangle' cell blocks, "
                f"got '{block.type}'."
            )
        if block.data.ndim != 2 or block.data.shape[1] != 3:
            raise ValueError("Triangle cells must have shape (n, 3).")

    if tol is None:
        extent = np.ptp(points, axis=0) if len(points) else np.zeros(3)
        tol = 1.0e-12 * max(1.0, float(np.max(extent, initial=0.0)))

    signed_distances = (points - origin) @ normal
    inside = keep_sign * signed_distances >= -tol

    block_sources = []
    block_triangles = []
    used_original = set()
    edge_keys = []
    seen_edges = set()

    for block in mesh.cells:
        sources = []
        triangles = []
        for local_index, triangle in enumerate(block.data):
            triangle = np.asarray(triangle, dtype=int)
            if np.all(inside[triangle]):
                output_triangles = [
                    tuple(("v", int(i)) for i in triangle),
                ]
            elif not np.any(inside[triangle]):
                continue
            else:
                output_triangles = _clip_triangle(
                    triangle, signed_distances, keep_sign, tol
                )
            for output_triangle in output_triangles:
                triangles.append(output_triangle)
                sources.append(local_index)
                for kind, value in output_triangle:
                    if kind == "v":
                        used_original.add(value)
                    else:
                        if value not in seen_edges:
                            seen_edges.add(value)
                            edge_keys.append(value)
        block_triangles.append(triangles)
        block_sources.append(np.asarray(sources, dtype=int))

    if remove_unused_points:
        used_original_indices = np.array(sorted(used_original), dtype=int)
    else:
        used_original_indices = np.arange(points.shape[0], dtype=int)

    old_to_new = np.full(points.shape[0], -1, dtype=int)
    old_to_new[used_original_indices] = np.arange(used_original_indices.size)

    new_points = [points[used_original_indices]]
    new_point_data = {
        name: [np.asarray(data)[used_original_indices]]
        for name, data in mesh.point_data.items()
    }

    edge_to_new = {}
    edge_points = []
    edge_point_data = {name: [] for name in mesh.point_data}
    next_point_index = used_original_indices.size
    for edge in edge_keys:
        i, j = edge
        di = signed_distances[i]
        dj = signed_distances[j]
        t = di / (di - dj)
        edge_to_new[edge] = next_point_index
        next_point_index += 1
        edge_points.append(points[i] + t * (points[j] - points[i]))
        for name, data in mesh.point_data.items():
            edge_point_data[name].append(
                _interpolate_point_data(np.asarray(data), i, j, t)
            )

    if edge_points:
        new_points.append(np.asarray(edge_points))
        for name in mesh.point_data:
            new_point_data[name].append(np.asarray(edge_point_data[name]))

    new_points = np.concatenate(new_points, axis=0)

    output_point_data = {
        name: np.concatenate(parts, axis=0)
        for name, parts in new_point_data.items()
    }

    output_cells = []
    output_cell_data = {}
    for name in mesh.cell_data:
        output_cell_data[name] = []

    source_blocks = []
    block_offset = 0
    for block_index, block in enumerate(mesh.cells):
        triangles = block_triangles[block_index]
        triangle_data = np.asarray(
            [
                _descriptor_vertices(output_triangle, old_to_new, edge_to_new)
                for output_triangle in triangles
            ],
            dtype=block.data.dtype,
        )
        if triangle_data.size == 0:
            triangle_data = triangle_data.reshape(0, 3)
        output_cells.append(
            CellBlock("triangle", triangle_data, tags=list(block.tags))
        )

        local_sources = block_sources[block_index]
        global_sources = local_sources + block_offset
        block_offset += len(block)
        source_blocks.append(global_sources)

        for name, values in mesh.cell_data.items():
            output_cell_data[name].append(
                np.asarray(values[block_index])[local_sources]
            )

    if source_data_name is not None:
        if source_data_name in output_cell_data:
            raise ValueError(
                f"Cell data '{source_data_name}' already exists. "
                "Choose another source_data_name."
            )
        output_cell_data[source_data_name] = source_blocks

    output_point_sets = _remap_point_sets(mesh.point_sets, old_to_new)
    output_cell_sets = _remap_cell_sets(
        mesh.cell_sets, block_sources, len(mesh.cells)
    )

    aliases = {}
    if source_data_name is not None:
        for alias in _SOURCE_ALIASES:
            if alias != source_data_name and alias not in output_cell_data:
                aliases[alias] = source_data_name
    output_cell_data = _CellDataWithSourceAliases(
        output_cell_data, aliases=aliases
    )

    result = Mesh(
        new_points,
        output_cells,
        point_data=output_point_data,
        cell_data=output_cell_data,
        field_data=copy.deepcopy(mesh.field_data),
        point_sets=output_point_sets,
        cell_sets=output_cell_sets,
        gmsh_periodic=copy.deepcopy(mesh.gmsh_periodic),
        info=copy.deepcopy(mesh.info),
    )

    if return_source_index:
        return result, source_blocks
    return result


clip = clip_mesh
clip_plane = clip_mesh
clip_with_plane = clip_mesh
clip_triangle_mesh = clip_mesh
cut = clip_mesh
cut_mesh = clip_mesh
cut_plane = clip_mesh
cut_with_plane = clip_mesh
cut_triangle_mesh = clip_mesh
plane_cut = clip_mesh
plane_clip = clip_mesh
slice = clip_mesh
slice_mesh = clip_mesh
slice_plane = clip_mesh
slice_with_plane = clip_mesh
