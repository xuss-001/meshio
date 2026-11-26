from __future__ import annotations

import copy

import numpy as np

from ._mesh import Mesh

_TETRA_FACES = np.array(
    [
        [1, 2, 3],
        [0, 3, 2],
        [0, 1, 3],
        [0, 2, 1],
    ],
    dtype=int,
)


def _oriented_tetra_faces(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Return tetrahedron faces oriented away from their opposite vertex."""
    faces = cells[:, _TETRA_FACES]
    opposite = cells[:, :, np.newaxis]

    point0 = points[faces[..., 0]]
    point1 = points[faces[..., 1]]
    point2 = points[faces[..., 2]]
    opposite_point = points[opposite[..., 0]]

    normals = np.cross(point1 - point0, point2 - point0)
    inward = np.einsum("...i,...i->...", normals, opposite_point - point0) > 0.0
    faces = faces.copy()
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces


def _subset_point_sets(
    point_sets: dict[str, np.ndarray],
    point_map: np.ndarray,
) -> dict[str, np.ndarray]:
    out = {}
    for name, members in point_sets.items():
        members = np.asarray(members)
        mapped = point_map[members]
        out[name] = mapped[mapped >= 0]
    return out


def _subset_cell_sets(
    cell_sets: dict[str, list[np.ndarray]],
    selected_cells: list[np.ndarray],
) -> dict[str, list[np.ndarray]]:
    out = {}
    for name, members_by_block in cell_sets.items():
        selected = []
        offset = 0
        for members, selected_cells_in_block in zip(
            members_by_block, selected_cells
        ):
            if members is not None:
                mask = np.isin(selected_cells_in_block, np.asarray(members))
                selected.append(offset + np.flatnonzero(mask))
            offset += len(selected_cells_in_block)
        if selected:
            out[name] = [np.concatenate(selected)]
        else:
            out[name] = [np.empty(0, dtype=int)]
    return out


def extract_surface(
    mesh: Mesh,
    remove_unused_points: bool = True,
    record_parent_ids: bool = True,
    parent_cell_data_name: str = "surface:parent_cell",
) -> Mesh:
    """Extract the outer triangle surface of a four-node tetrahedral mesh.

    Faces shared by two tetrahedra are removed. The remaining faces are
    oriented consistently outwards. Point data and cell data are preserved,
    and every output triangle can be traced back to its source tetrahedron
    through ``cell_data[parent_cell_data_name]``.

    :param mesh: Input mesh. All cell blocks must contain four-node tetrahedra.
    :param remove_unused_points: If true, keep only points referenced by the
        extracted surface. Point data and point sets are subset accordingly.
    :param record_parent_ids: Add a cell data array containing the zero-based
        index of each source tetrahedron.
    :param parent_cell_data_name: Name of the source-cell data array.
    :returns: A new mesh containing one triangle cell block.

    Example::

        import meshio

        volume = meshio.Mesh(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [("tetra", [[0, 1, 2, 3]])],
            cell_data={"material": [[7]]},
        )
        surface = meshio.extract_surface(volume)
        assert surface.cells_dict["triangle"].shape == (4, 3)
        assert surface.cell_data["surface:parent_cell"][0].tolist() == [0] * 4
    """
    if not mesh.cells:
        raise ValueError("extract_surface requires at least one tetra cell block.")

    invalid_types = sorted({cell_block.type for cell_block in mesh.cells} - {"tetra"})
    if invalid_types:
        raise ValueError(
            "extract_surface only supports four-node 'tetra' cells; found "
            + ", ".join(repr(cell_type) for cell_type in invalid_types)
            + "."
        )

    if mesh.points.ndim != 2 or mesh.points.shape[1] < 3:
        raise ValueError(
            "extract_surface requires three-dimensional point coordinates."
        )

    for block_index, cell_block in enumerate(mesh.cells):
        if cell_block.data.ndim != 2 or cell_block.data.shape[1] != 4:
            raise ValueError(
                f"Tetra cell block {block_index} must have shape (n, 4), "
                f"not {cell_block.data.shape}."
            )
        if not np.issubdtype(cell_block.data.dtype, np.integer):
            raise ValueError(
                f"Tetra cell block {block_index} must contain integer point indices."
            )

    points3d = np.asarray(mesh.points[:, :3])
    face_blocks = []
    source_cells = []
    cell_offsets = np.cumsum([0] + [len(cell_block) for cell_block in mesh.cells])
    for block_index, cell_block in enumerate(mesh.cells):
        cells = np.asarray(cell_block.data)
        face_blocks.append(_oriented_tetra_faces(points3d, cells).reshape(-1, 3))
        source_cells.append(
            cell_offsets[block_index] + np.repeat(np.arange(len(cells)), 4)
        )

    faces = np.concatenate(face_blocks)
    source_cells = np.concatenate(source_cells)

    face_keys = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(
        face_keys, axis=0, return_inverse=True, return_counts=True
    )
    boundary = counts[inverse] == 1

    faces = faces[boundary]
    source_cells = source_cells[boundary]

    if remove_unused_points:
        used_points = np.unique(faces)
    else:
        used_points = np.arange(len(mesh.points))

    point_map = np.full(len(mesh.points), -1, dtype=int)
    point_map[used_points] = np.arange(len(used_points))
    faces = point_map[faces]

    point_data = {
        name: np.asarray(data)[used_points].copy()
        for name, data in mesh.point_data.items()
    }

    output_points = np.asarray(mesh.points)[used_points].copy()

    selected_cells = []
    for block_index in range(len(mesh.cells)):
        in_block = (source_cells >= cell_offsets[block_index]) & (
            source_cells < cell_offsets[block_index + 1]
        )
        selected_cells.append(source_cells[in_block] - cell_offsets[block_index])

    cell_data = {}
    for name, data_by_block in mesh.cell_data.items():
        gathered = []
        for data, selected_cells_in_block in zip(data_by_block, selected_cells):
            gathered.append(np.asarray(data)[selected_cells_in_block])
        cell_data[name] = [np.concatenate(gathered)]

    if record_parent_ids:
        if parent_cell_data_name in cell_data:
            raise ValueError(
                f"cell_data already contains '{parent_cell_data_name}'; choose a "
                "different parent_cell_data_name."
            )
        cell_data[parent_cell_data_name] = [source_cells.copy()]

    if remove_unused_points:
        point_sets = _subset_point_sets(mesh.point_sets, point_map)
    else:
        point_sets = copy.deepcopy(mesh.point_sets)

    return Mesh(
        output_points,
        [("triangle", faces)],
        point_data=point_data,
        cell_data=cell_data,
        field_data=copy.deepcopy(mesh.field_data),
        point_sets=point_sets,
        cell_sets=_subset_cell_sets(mesh.cell_sets, selected_cells),
        info=copy.deepcopy(mesh.info),
    )
