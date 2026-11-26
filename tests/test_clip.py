import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import meshio


def _square_mesh():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    return meshio.Mesh(
        points,
        [("triangle", [[0, 1, 2], [0, 2, 3]])],
        point_data={
            "temperature": np.array([0.0, 1.0, 2.0, 3.0]),
            "color": np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                ]
            ),
        },
        cell_data={"material": [np.array([10, 20])]},
        cell_sets={"zone": [[np.array([1])]]},
        point_sets={"fixed": np.array([0, 3])},
    )


def test_clip_square_keeps_attributes_and_source_cells():
    mesh = _square_mesh()
    original = mesh.copy()

    clipped = meshio.clip_mesh(
        mesh,
        plane_origin=[0.5, 0.0, 0.0],
        plane_normal=[1.0, 0.0, 0.0],
        keep_side="negative",
    )

    assert all(cell.type == "triangle" for cell in clipped.cells)
    assert_clipped_matches_square_expectations(clipped)

    # The input mesh is untouched.
    assert_array_equal(mesh.points, original.points)
    assert_array_equal(mesh.cells[0].data, original.cells[0].data)
    for name in mesh.point_data:
        assert_array_equal(mesh.point_data[name], original.point_data[name])
    for name in mesh.cell_data:
        assert_array_equal(mesh.cell_data[name][0], original.cell_data[name][0])
    for name in mesh.cell_sets:
        assert_array_equal(mesh.cell_sets[name][0][0], original.cell_sets[name][0][0])


def assert_clipped_matches_square_expectations(clipped):
    assert clipped.points.shape == (5, 3)
    assert clipped.cells[0].data.shape == (3, 3)

    # Only points on the kept side remain. The three new vertices are shared
    # between the two source triangles where their source edges are shared.
    assert_allclose(
        np.sort(clipped.points[:, 0]),
        np.array([0.0, 0.0, 0.5, 0.5, 0.5]),
    )
    assert_allclose(clipped.point_data["temperature"], [0.0, 3.0, 0.5, 1.0, 2.5])

    # Each child triangle inherits the material of its source triangle.
    assert_array_equal(clipped.cell_data["material"][0], [10, 20, 20])
    assert_array_equal(clipped.cell_data["original_cell_index"][0], [0, 1, 1])

    # Cell sets are remapped to the split triangles.
    assert_array_equal(clipped.cell_sets["zone"][0], [1, 2])

    # Point sets only retain existing members; the cut vertices are not members.
    assert_array_equal(clipped.point_sets["fixed"], [0, 1])

    # The cut vertex on the original diagonal is created only once and is shared
    # by triangles from both sides of that diagonal.
    diagonal_cut = np.flatnonzero(
        np.all(clipped.points == np.array([0.5, 0.5, 0.0]), axis=1)
    )
    assert len(diagonal_cut) == 1
    assert np.sum(clipped.cells[0].data == diagonal_cut[0]) == 2


def test_color_seam_is_not_merged_by_clipping():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
    )
    colors = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mesh = meshio.Mesh(
        points,
        [("triangle", [[0, 1, 2], [4, 6, 5], [5, 6, 7]])],
        point_data={"color": colors},
    )

    clipped = meshio.clip_mesh(
        mesh, [0.0, 0.5, 0.0], [0.0, 1.0, 0.0], keep_side="negative"
    )

    seam_point = np.array([0.5, 0.0, 0.0])
    seam_vertices = np.flatnonzero(np.all(clipped.points == seam_point, axis=1))
    assert len(seam_vertices) == 2
    assert_array_equal(clipped.point_data["color"][seam_vertices], colors[[1, 4]])

    # Linear interpolation must not average colors across a duplicated seam.
    assert {tuple(color) for color in clipped.point_data["color"]} == {
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    }


def test_clip_positive_side_and_empty_result():
    mesh = _square_mesh()

    clipped = meshio.clip_mesh(
        mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], keep_side="positive"
    )
    assert np.all(clipped.points[:, 0] >= 0.5)
    assert clipped.cells[0].data.shape == (3, 3)

    empty = mesh.clip([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], keep_side="positive")
    assert empty.points.shape == (0, 3)
    assert empty.cells == []
    assert empty.cell_data["material"] == []
    assert empty.cell_data["original_cell_index"] == []


def test_clip_keyword_aliases():
    mesh = _square_mesh()
    clipped = meshio.clip_plane(
        mesh, origin=[0.5, 0.0, 0.0], normal=[1.0, 0.0, 0.0], keep="negative"
    )
    assert clipped.cells[0].data.shape == (3, 3)

    clipped = mesh.clip_triangles(
        [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], side="negative"
    )
    assert clipped.cells[0].data.shape == (3, 3)


def test_clip_preserves_cell_blocks_and_global_source_indices():
    mesh = meshio.Mesh(
        _square_mesh().points,
        [
            ("triangle", [[0, 1, 2]]),
            ("triangle", [[0, 2, 3]]),
        ],
        cell_data={"material": [np.array([10]), np.array([20])]},
        cell_sets={"zone": [[np.array([0])], [np.array([0])]]},
    )
    clipped = meshio.clip_mesh(
        mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], keep_side="negative"
    )

    assert [len(cell) for cell in clipped.cells] == [1, 2]
    assert_array_equal(clipped.cell_data["material"][0], [10])
    assert_array_equal(clipped.cell_data["material"][1], [20, 20])
    assert_array_equal(clipped.cell_data["original_cell_index"][0], [0])
    assert_array_equal(clipped.cell_data["original_cell_index"][1], [1, 1])
    assert_array_equal(clipped.cell_sets["zone"][0], [0])
    assert_array_equal(clipped.cell_sets["zone"][1], [0, 1])


def test_clip_rejects_non_triangle_mesh():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [("quad", [[0, 1, 2, 3]])],
    )
    with pytest.raises(ValueError, match="only triangle"):
        meshio.clip_mesh(mesh, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="3D"):
        meshio.clip_mesh(
            meshio.Mesh(
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [("triangle", [[0, 1, 2]])],
            ),
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        )


def test_clipped_mesh_can_be_written_and_read(tmp_path):
    clipped = meshio.clip_mesh(
        _square_mesh(),
        [0.5, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        keep_side="negative",
    )
    path = tmp_path / "clipped.vtk"
    clipped.write(path)
    loaded = meshio.read(path)

    assert loaded.cells[0].type == "triangle"
    assert loaded.points.shape == clipped.points.shape
    assert_array_equal(loaded.cell_data["original_cell_index"][0], [0, 1, 1])
