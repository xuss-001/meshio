import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import meshio


def test_clip_single_triangle_preserves_data():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2]])],
        point_data={
            "depth": [0.0, 1.0, 2.0],
            "color": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        },
        cell_data={"material": [[7]]},
        cell_sets={"regions": [[0]]},
    )

    cut = meshio.clip_mesh(mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])

    assert_allclose(
        cut.points,
        [[1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
    )
    assert_array_equal(cut.cells[0].data, [[1, 0, 2]])
    assert_allclose(cut.point_data["depth"], [1.0, 0.5, 1.5])
    assert_allclose(
        cut.point_data["color"],
        [[0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5]],
    )
    assert_array_equal(cut.cell_data["material"][0], [7])
    assert_array_equal(cut.cell_data["original_cell_index"][0], [0])
    assert_array_equal(cut.cell_sets["regions"][0], [0])


def test_clip_adjacent_faces_share_new_vertex():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2], [0, 2, 3]])],
        point_data={
            "x": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        },
    )

    cut = meshio.clip_mesh(mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])

    diagonal_hits = np.nonzero(
        np.all(np.isclose(cut.points, [0.5, 0.5, 0.0]), axis=1)
    )[0]
    assert diagonal_hits.size == 1
    diagonal_index = diagonal_hits[0]
    assert np.sum(cut.cells[0].data == diagonal_index) == 2
    assert_array_equal(cut.point_data["x"][diagonal_index], [0.5, 0.5, 0.0])
    assert_array_equal(cut.cell_data["original_cell_index"][0], [0, 0, 1])


def test_clip_does_not_merge_color_seams():
    points = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ]
    colors = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mesh = meshio.Mesh(
        points,
        [("triangle", [[0, 1, 2], [3, 4, 5]])],
        point_data={"color": colors},
    )

    cut = meshio.clip_mesh(mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])

    seam_hits = np.nonzero(
        np.all(np.isclose(cut.points, [0.5, 0.5, 0.0]), axis=1)
    )[0]
    assert seam_hits.size == 2
    assert_array_equal(cut.point_data["color"][seam_hits[0]], [1.0, 0.0, 0.0])
    assert_array_equal(cut.point_data["color"][seam_hits[1]], [0.0, 0.0, 1.0])


def test_clip_material_and_cell_set_follow_split_faces():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2], [0, 2, 3]])],
        cell_data={"material": [[3, 9]]},
        cell_sets={"steel": [[1]], "all": [[0, 1]]},
    )

    cut = meshio.clip_mesh(mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])

    assert_array_equal(cut.cell_data["material"][0], [3, 3, 9])
    assert_array_equal(cut.cell_sets["steel"][0], [2])
    assert_array_equal(cut.cell_sets["all"][0], [0, 1, 2])


def test_clip_does_not_modify_input():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2]])],
        point_data={"depth": [0.0, 1.0, 2.0]},
        cell_data={"material": [[7]]},
    )
    points_before = mesh.points.copy()
    cells_before = mesh.cells[0].data.copy()
    depth_before = mesh.point_data["depth"].copy()
    material_before = mesh.cell_data["material"][0].copy()

    mesh.cut_with_plane([0.5, 0.0, 0.0], [1.0, 0.0, 0.0])

    assert_array_equal(mesh.points, points_before)
    assert_array_equal(mesh.cells[0].data, cells_before)
    assert_array_equal(mesh.point_data["depth"], depth_before)
    assert_array_equal(mesh.cell_data["material"][0], material_before)


def test_clip_negative_side_and_points_on_plane():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2]])],
    )

    cut = meshio.clip_mesh(
        mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], keep_side="-"
    )

    assert_allclose(
        cut.points,
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
    )
    assert_array_equal(cut.cells[0].data, [[0, 2, 3], [0, 3, 1]])


def test_clip_plane_coefficients():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2]])],
    )

    cut = meshio.clip_mesh(mesh, plane=[1.0, 0.0, 0.0, -0.5])

    assert_allclose(cut.points[0], [1.0, 0.0, 0.0])
    assert cut.cells[0].data.shape == (1, 3)


def test_clip_rejects_non_triangle_cells():
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        [("quad", [[0, 1, 2, 3]])],
    )

    with pytest.raises(ValueError, match="only 'triangle'"):
        meshio.clip_mesh(mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])


def test_clip_result_can_be_written(tmp_path):
    mesh = meshio.Mesh(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        [("triangle", [[0, 1, 2]])],
        point_data={"color": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]},
        cell_data={"material": [[5]]},
    )
    cut = meshio.clip_mesh(mesh, [0.5, 0.0, 0.0], [1.0, 0.0, 0.0])

    path = tmp_path / "cut.vtu"
    cut.write(path)
    read = meshio.read(path)

    assert_allclose(read.points, cut.points)
    assert_array_equal(read.cells[0].data, cut.cells[0].data)
    assert_allclose(read.point_data["color"], cut.point_data["color"])
    assert_array_equal(read.cell_data["material"][0], [5])
    assert_array_equal(read.cell_data["original_cell_index"][0], [0])
