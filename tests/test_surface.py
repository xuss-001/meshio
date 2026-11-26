import numpy as np
import pytest
from numpy.testing import assert_array_equal

import meshio


def _signed_volume(points, triangles):
    volume = 0.0
    for triangle in triangles:
        point0, point1, point2 = points[triangle]
        volume += np.dot(point0, np.cross(point1, point2)) / 6.0
    return volume


def _directed_edges(triangles):
    return [
        edge
        for triangle in triangles
        for edge in [
            (triangle[0], triangle[1]),
            (triangle[1], triangle[2]),
            (triangle[2], triangle[0]),
        ]
    ]


def test_extract_surface_single_tetrahedron():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [("tetra", [[0, 2, 1, 3]])],
        point_data={"temperature": [1.0, 2.0, 3.0, 4.0]},
        cell_data={"material": [[7]]},
    )

    surface = meshio.extract_surface(mesh)

    assert len(surface.cells) == 1
    assert surface.cells[0].type == "triangle"
    triangles = surface.cells_dict["triangle"]
    assert triangles.shape == (4, 3)
    assert surface.points.shape == (4, 3)
    assert_array_equal(surface.point_data["temperature"], [1.0, 2.0, 3.0, 4.0])
    assert_array_equal(surface.cell_data["material"][0], [7, 7, 7, 7])
    assert_array_equal(surface.cell_data["surface:parent_cell"][0], [0, 0, 0, 0])

    center = mesh.points.mean(axis=0)
    for triangle in triangles:
        point0, point1, point2 = surface.points[triangle]
        normal = np.cross(point1 - point0, point2 - point0)
        assert np.dot(normal, point0 - center) > 0.0


def test_extract_surface_multiple_tetra_blocks_and_data():
    mesh = meshio.Mesh(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.5],
            [9.0, 9.0, 9.0],
        ],
        [
            ("tetra", [[0, 1, 2, 4]]),
            ("tetra", [[0, 2, 3, 4]]),
        ],
        point_data={"temperature": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]},
        cell_data={"material": [[100], [200]]},
        point_sets={"corners": [0, 3], "unused": [5]},
        cell_sets={"part0": [[0], []], "part1": [[], [0]]},
    )
    original_points = mesh.points.copy()
    original_material = mesh.cell_data["material"][0].copy()

    surface = mesh.extract_surface()

    triangles = surface.cells_dict["triangle"]
    assert triangles.shape == (6, 3)
    assert surface.points.shape == (5, 3)
    assert not np.any(np.all(surface.points == [9.0, 9.0, 9.0], axis=1))
    assert_array_equal(
        surface.point_data["temperature"], [10.0, 20.0, 30.0, 40.0, 50.0]
    )
    assert_array_equal(surface.cell_data["material"][0], [100, 100, 100, 200, 200, 200])
    assert_array_equal(
        surface.cell_data["surface:parent_cell"][0], [0, 0, 0, 1, 1, 1]
    )
    assert_array_equal(surface.point_sets["corners"], [0, 3])
    assert surface.point_sets["unused"].size == 0
    assert_array_equal(surface.cell_sets["part0"][0], [0, 1, 2])
    assert_array_equal(surface.cell_sets["part1"][0], [3, 4, 5])

    shared_face = tuple(sorted([0, 2, 4]))
    face_keys = [tuple(sorted(triangle)) for triangle in triangles]
    assert shared_face not in face_keys

    directed_edges = _directed_edges(triangles)
    assert len(directed_edges) == len(set(directed_edges))
    assert _signed_volume(surface.points, triangles) > 0.0

    assert_array_equal(mesh.points, original_points)
    assert_array_equal(mesh.cell_data["material"][0], original_material)
    assert not np.shares_memory(surface.points, mesh.points)
    assert not np.shares_memory(
        surface.point_data["temperature"], mesh.point_data["temperature"]
    )


def test_extract_surface_closed_cube_multiple_blocks():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    tetrahedra = [
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
        [0, 5, 1, 6],
    ]
    mesh = meshio.Mesh(
        points,
        [("tetra", tetrahedra[:3]), ("tetra", tetrahedra[3:])],
        cell_data={"material": [[1, 2, 3], [4, 5, 6]]},
    )

    surface = meshio.extract_surface(mesh)

    triangles = surface.cells_dict["triangle"]
    assert triangles.shape == (12, 3)
    assert surface.points.shape == (8, 3)
    assert_array_equal(
        surface.cell_data["surface:parent_cell"][0],
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
    )
    assert_array_equal(
        surface.cell_data["material"][0], [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    )
    assert np.isclose(_signed_volume(surface.points, triangles), 1.0)
    directed_edges = _directed_edges(triangles)
    assert len(directed_edges) == len(set(directed_edges))


def test_extract_surface_keeps_unused_points_on_request():
    mesh = meshio.Mesh(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [9.0, 9.0, 9.0],
        ],
        [("tetra", [[0, 1, 2, 3]])],
        point_data={"temperature": [1.0, 2.0, 3.0, 4.0, 5.0]},
    )

    surface = meshio.extract_surface(mesh, remove_unused_points=False)

    assert surface.points.shape == (5, 3)
    assert_array_equal(
        surface.point_data["temperature"], [1.0, 2.0, 3.0, 4.0, 5.0]
    )


def test_extract_surface_write_read(tmp_path):
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [("tetra", [[0, 1, 2, 3]])],
        point_data={"temperature": [1.0, 2.0, 3.0, 4.0]},
        cell_data={"material": [[7]]},
    )
    surface = meshio.extract_surface(mesh)
    filename = tmp_path / "surface.vtu"

    surface.write(filename)
    reloaded = meshio.read(filename)

    assert_array_equal(reloaded.points, surface.points)
    assert_array_equal(
        reloaded.cells_dict["triangle"], surface.cells_dict["triangle"]
    )
    assert set(reloaded.point_data) == set(surface.point_data)
    assert set(reloaded.cell_data) == set(surface.cell_data)
    for name in surface.point_data:
        assert_array_equal(reloaded.point_data[name], surface.point_data[name])
    for name in surface.cell_data:
        assert_array_equal(reloaded.cell_data[name][0], surface.cell_data[name][0])


def test_extract_surface_parent_ids_options():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [("tetra", [[0, 1, 2, 3]])],
    )

    without_parents = meshio.extract_surface(mesh, record_parent_ids=False)
    assert without_parents.cell_data == {}

    renamed = meshio.extract_surface(
        mesh, parent_cell_data_name="original_tetrahedron"
    )
    assert_array_equal(
        renamed.cell_data["original_tetrahedron"][0], [0, 0, 0, 0]
    )


@pytest.mark.parametrize("cell_type", ["tetra10", "hexahedron"])
def test_extract_surface_rejects_unsupported_cells(cell_type):
    if cell_type == "tetra10":
        cells = [("tetra10", [np.arange(10)])]
        points = np.random.default_rng(0).random((10, 3))
    else:
        cells = [("hexahedron", [np.arange(8)])]
        points = np.random.default_rng(0).random((8, 3))
    mesh = meshio.Mesh(points, cells)

    with pytest.raises(ValueError, match="only supports four-node 'tetra' cells"):
        meshio.extract_surface(mesh)
