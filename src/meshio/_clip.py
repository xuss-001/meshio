from __future__ import annotations

import copy

import numpy as np
from numpy.typing import ArrayLike

from ._mesh import CellBlock, Mesh


def _normalise_keep_side(keep_side) -> bool:
    """Return True when the positive side of the plane is kept."""
    if isinstance(keep_side, (bool, np.bool_)):
        return bool(keep_side)

    if isinstance(keep_side, (int, np.integer)):
        if keep_side > 0:
            return True
        if keep_side < 0:
            return False
        raise ValueError("keep_side must be positive or negative, not zero.")

    if not isinstance(keep_side, str):
        raise ValueError(
            "keep_side must be 'positive' or 'negative' "
            "(also accepted: 'above', 'below', '+', '-')."
        )

    value = keep_side.strip().lower()
    if value in {"positive", "above", "normal", "front", "+"}:
        return True
    if value in {"negative", "below", "anti-normal", "back", "-"}:
        return False

    raise ValueError(
        f"Unknown keep_side {keep_side!r}. Use 'positive' or 'negative'."
    )


def _interpolate_point_data(data: np.ndarray, a: int, b: int, t: float):
    if data.dtype.kind in "biufc":
        dtype = np.result_type(data.dtype, np.float64)
        value_a = data[a].astype(dtype, copy=False)
        value_b = data[b].astype(dtype, copy=False)
        return value_a + t * (value_b - value_a)

    # There is no meaningful linear interpolation for strings/objects. Choose the
    # nearest endpoint instead, without ever merging vertices by position.
    return data[a] if t <= 0.5 else data[b]


def _point_data_dtype(data: np.ndarray, has_new_points: bool):
    if data.dtype.kind in "biufc" and has_new_points:
        return np.result_type(data.dtype, np.float64)
    return data.dtype


def clip_mesh(
    mesh: Mesh,
    plane_origin: ArrayLike | None = None,
    plane_normal: ArrayLike | None = None,
    keep_side: str = "positive",
    *,
    origin=None,
    normal=None,
    keep=None,
    side=None,
    source_cell_key: str = "original_cell_index",
    cell_data_name: str | None = None,
    tol: float | None = None,
) -> Mesh:
    """Clip a triangle mesh with a plane and return a new mesh.

    Only the part on ``keep_side`` of the plane is kept. ``"positive"`` means the
    side into which ``plane_normal`` points. The cut is left open; no cap cells are
    generated.

    Point data is linearly interpolated at newly created edge intersections.
    Vertices are never merged by coordinate, so duplicated vertices that encode
    color seams stay duplicated. Cell data and cell sets are copied to every
    triangle produced from the corresponding source triangle. The output also
    contains ``cell_data[source_cell_key]`` with the flattened index of the source
    triangle in the input mesh.

    Parameters
    ----------
    mesh:
        A mesh consisting only of ordinary (three-node) triangle cells. The input
        is not modified.
    plane_origin:
        A point on the clipping plane.
    plane_normal:
        A nonzero normal vector. Its length is irrelevant.
    keep_side:
        ``"positive"`` (the side pointed to by ``plane_normal``) or ``"negative"``.
        The plane itself is considered part of the kept side.
    source_cell_key:
        Name of the cell-data array that records the source triangle index.
    tol:
        Optional distance tolerance for classifying points as on the plane.

    Returns
    -------
    meshio.Mesh
        A new triangle mesh.
    """
    if keep is not None and side is not None:
        raise ValueError("Pass at most one of 'keep' and 'side'.")
    if keep is not None:
        keep_side = keep
    if side is not None:
        keep_side = side

    if origin is not None:
        if plane_origin is not None:
            raise ValueError("Pass only one of 'plane_origin' and 'origin'.")
        plane_origin = origin
    if normal is not None:
        if plane_normal is not None:
            raise ValueError("Pass only one of 'plane_normal' and 'normal'.")
        plane_normal = normal
    if plane_origin is None or plane_normal is None:
        raise ValueError("plane_origin and plane_normal are required.")

    if cell_data_name is not None:
        if (
            source_cell_key != "original_cell_index"
            and source_cell_key != cell_data_name
        ):
            raise ValueError(
                "Pass only one of 'source_cell_key' and 'cell_data_name'."
            )
        source_cell_key = cell_data_name
    if not isinstance(source_cell_key, str) or not source_cell_key:
        raise ValueError("source_cell_key must be a non-empty string.")
    if source_cell_key in mesh.cell_data:
        raise ValueError(
            f"cell_data already contains {source_cell_key!r}; "
            "choose another source_cell_key."
        )

    points = np.asarray(mesh.points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Plane clipping requires a 3D triangle mesh.")
    if not all(block.type == "triangle" for block in mesh.cells):
        raise ValueError("Plane clipping currently supports only triangle cells.")

    origin = np.asarray(plane_origin, dtype=float)
    normal = np.asarray(plane_normal, dtype=float)
    if origin.shape != (3,):
        raise ValueError("plane_origin must contain exactly three coordinates.")
    if normal.shape != (3,):
        raise ValueError("plane_normal must contain exactly three coordinates.")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(normal)):
        raise ValueError("plane_origin and plane_normal must be finite.")

    normal_length = np.linalg.norm(normal)
    if not np.isfinite(normal_length) or normal_length == 0.0:
        raise ValueError("plane_normal must be nonzero.")
    normal = normal / normal_length

    keep_positive = _normalise_keep_side(keep_side)

    if tol is None:
        if len(points) == 0:
            scale = 1.0
        else:
            scale = float(np.linalg.norm(np.ptp(points, axis=0)))
        tol = 1e-12 * max(1.0, scale)
    else:
        tol = float(tol)
        if not np.isfinite(tol) or tol < 0.0:
            raise ValueError("tol must be a finite, non-negative number.")

    signed_distance = (points - origin) @ normal
    sign = np.where(
        signed_distance > tol,
        1,
        np.where(signed_distance < -tol, -1, 0),
    )

    def is_inside(vertex: int) -> bool:
        return sign[vertex] >= 0 if keep_positive else sign[vertex] <= 0

    # Intersections are keyed by the two *original vertex indices*. This keeps
    # adjacent triangles watertight and keeps coincident-but-distinct vertices
    # (for example color seams) separate.
    edge_vertices: dict[tuple[int, int], int] = {}
    new_vertices: list[tuple[int, int, float]] = []

    def crossing_vertex(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        try:
            return edge_vertices[key]
        except KeyError:
            pass

        da = signed_distance[key[0]]
        db = signed_distance[key[1]]
        t = float(da / (da - db))
        t = min(1.0, max(0.0, t))

        vertex = -len(new_vertices) - 1
        edge_vertices[key] = vertex
        new_vertices.append((key[0], key[1], t))
        return vertex

    def clip_triangle(triangle) -> list[tuple[int, int, int]]:
        polygon: list[int] = []

        def append(vertex: int):
            if not polygon or polygon[-1] != vertex:
                polygon.append(vertex)

        for k in range(3):
            a = int(triangle[k])
            b = int(triangle[(k + 1) % 3])
            if is_inside(a):
                append(a)
            if sign[a] * sign[b] < 0:
                append(crossing_vertex(a, b))

        if len(polygon) > 1 and polygon[0] == polygon[-1]:
            polygon.pop()

        if len(polygon) < 3:
            return []
        if len(polygon) == 3:
            return [tuple(polygon)]

        # The clipped triangle is convex, so a fan preserves its winding.
        return [
            (polygon[0], polygon[k], polygon[k + 1])
            for k in range(1, len(polygon) - 1)
        ]

    block_triangles: list[list[list[tuple[int, int, int]]]] = []
    for block in mesh.cells:
        block_triangles.append([clip_triangle(tri) for tri in block.data])

    used_old = sorted(
        {
            vertex
            for triangles in block_triangles
            for triangle in triangles
            for child in triangle
            for vertex in child
            if vertex >= 0
        }
    )
    old_to_new = {vertex: k for k, vertex in enumerate(used_old)}
    new_offset = len(used_old)

    def remap(vertex: int) -> int:
        return old_to_new[vertex] if vertex >= 0 else new_offset - vertex - 1

    point_dtype = np.result_type(points.dtype, np.float64)
    output_points = np.empty((len(used_old) + len(new_vertices), 3), dtype=point_dtype)
    if used_old:
        output_points[: len(used_old)] = points[used_old]
    for k, (a, b, t) in enumerate(new_vertices):
        pa = points[a].astype(point_dtype, copy=False)
        pb = points[b].astype(point_dtype, copy=False)
        output_points[new_offset + k] = pa + t * (pb - pa)

    has_new_points = bool(new_vertices)
    output_point_data = {}
    for name, values in mesh.point_data.items():
        values = np.asarray(values)
        dtype = _point_data_dtype(values, has_new_points)
        output_values = np.empty(
            (len(output_points),) + values.shape[1:], dtype=dtype
        )
        if used_old:
            output_values[: len(used_old)] = values[used_old]
        for k, (a, b, t) in enumerate(new_vertices):
            output_values[new_offset + k] = _interpolate_point_data(values, a, b, t)
        output_point_data[name] = output_values

    output_cells: list[CellBlock] = []
    output_cell_data = {name: [] for name in mesh.cell_data}
    output_cell_data[source_cell_key] = []
    block_has_output: list[bool] = []

    source_offset = 0
    for block_index, (block, triangles) in enumerate(
        zip(mesh.cells, block_triangles)
    ):
        output_children = [
            [tuple(remap(vertex) for vertex in child) for child in children]
            for children in triangles
        ]
        source_cells = [
            local
            for local, children in enumerate(output_children)
            for _ in children
        ]

        if not source_cells:
            block_has_output.append(False)
            source_offset += len(block)
            continue

        block_has_output.append(True)
        data = np.asarray(
            [child for children in output_children for child in children],
            dtype=int,
        )
        output_cells.append(CellBlock("triangle", data, tags=copy.deepcopy(block.tags)))

        for name, blocks in mesh.cell_data.items():
            output_cell_data[name].append(np.asarray(blocks[block_index])[source_cells])

        output_cell_data[source_cell_key].append(
            np.asarray(source_cells, dtype=int) + source_offset
        )
        source_offset += len(block)

    output_cell_sets = {}
    for name, set_blocks in mesh.cell_sets.items():
        output_blocks = []
        for block_index, triangles in enumerate(block_triangles):
            if not block_has_output[block_index]:
                continue

            members = set_blocks[block_index]
            if members is None:
                output_blocks.append(None)
                continue

            member_mask = np.zeros(len(triangles), dtype=bool)
            member_mask[np.asarray(members, dtype=int)] = True
            offsets = np.cumsum([0] + [len(children) for children in triangles])
            output_blocks.append(
                np.asarray(
                    [
                        child_index
                        for local, children in enumerate(triangles)
                        if member_mask[local]
                        for child_index in range(offsets[local], offsets[local + 1])
                    ],
                    dtype=int,
                )
            )
        output_cell_sets[name] = output_blocks

    output_point_sets = {}
    for name, members in mesh.point_sets.items():
        member_mask = np.zeros(len(points), dtype=bool)
        member_mask[np.asarray(members, dtype=int)] = True
        old_members = [
            old_to_new[vertex] for vertex in used_old if member_mask[vertex]
        ]
        new_members = [
            new_offset + k
            for k, (a, b, _) in enumerate(new_vertices)
            if member_mask[a] and member_mask[b]
        ]
        output_point_sets[name] = np.asarray(old_members + new_members, dtype=int)

    return Mesh(
        output_points,
        output_cells,
        point_data=output_point_data,
        cell_data=output_cell_data,
        field_data=copy.deepcopy(mesh.field_data),
        point_sets=output_point_sets,
        cell_sets=output_cell_sets,
        gmsh_periodic=None,
        info=copy.deepcopy(mesh.info),
    )


clip_triangle_mesh = clip_mesh
clip_triangles = clip_mesh
clip_plane = clip_mesh

__all__ = ["clip_mesh", "clip_triangle_mesh", "clip_triangles", "clip_plane"]
