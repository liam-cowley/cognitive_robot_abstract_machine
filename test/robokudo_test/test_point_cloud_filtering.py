"""
The point cloud filters find the same points as the Open3D methods they stand in for.
"""

from __future__ import annotations

# %% imports
import numpy as np
import numpy.typing as npt
import open3d
import pytest
import torch

from krrood_spatial_math.spatial_types import Point2
from robokudo.point_clouds.largest_cluster import LargestCluster
from robokudo.point_clouds.statistical_outliers import PointPixels, StatisticalOutliers
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution

# %% fixtures


@pytest.fixture
def camera_model() -> PinholeCameraModel:
    """
    :return: A camera of 160 by 120 pixels.
    """
    return PinholeCameraModel(
        image_resolution=CameraResolution(width=160, height=120),
        focal_length_x=130.0,
        focal_length_y=130.0,
        principal_point=Point2(x=80.0, y=60.0),
    )


@pytest.fixture(params=range(3))
def basket_points(
    request: pytest.FixtureRequest, camera_model: PinholeCameraModel
) -> npt.NDArray[np.float64]:
    """
    :return: The noisy points of a box with slanted walls in front of a floor, some of
        them measured far off.
    """
    random = np.random.default_rng(request.param)
    rows, columns = np.mgrid[20:100, 30:130]
    depth = np.full(rows.shape, 1.1)
    depth[10:70, 10:90] = 0.6
    depth[15:65, 15:85] = np.linspace(0.6, 0.85, 50)[:, None]
    depth += random.normal(0.0, 0.002, depth.shape)
    stray = random.random(depth.shape) < 0.01
    depth[stray] += random.uniform(-0.2, 0.2, stray.sum())
    return np.column_stack(
        [
            ((columns - 80.0) * depth / camera_model.focal_length_x).ravel(),
            ((rows - 60.0) * depth / camera_model.focal_length_y).ravel(),
            depth.ravel(),
        ]
    )


def open3d_cloud(points: npt.NDArray[np.float64]) -> open3d.geometry.PointCloud:
    """
    :return: A cloud of the points.
    """
    return open3d.geometry.PointCloud(open3d.utility.Vector3dVector(points))


# %% largest cluster


@pytest.mark.parametrize("neighbourhood_radius", [0.015, 0.02, 0.08])
@pytest.mark.parametrize("minimum_neighbours", [5, 20, 90])
def test_the_largest_cluster_is_the_one_dbscan_finds(
    basket_points: npt.NDArray[np.float64],
    neighbourhood_radius: float,
    minimum_neighbours: int,
) -> None:
    """
    The largest cluster has the size of DBSCAN's largest, and its core points are those
    of one DBSCAN cluster.
    """
    labels = np.asarray(
        open3d_cloud(basket_points).cluster_dbscan(
            eps=neighbourhood_radius, min_points=minimum_neighbours
        )
    )
    cluster = LargestCluster(
        points=basket_points,
        neighbourhood_radius=neighbourhood_radius,
        minimum_neighbours=minimum_neighbours,
    )

    members = cluster.find_members()

    if not (labels >= 0).any():
        assert len(members) == 0
        return
    is_core = cluster.core_points(grid_positions=cluster.grid_positions())
    core_members = members[is_core[members]]
    (label,) = np.unique(labels[core_members])
    assert np.array_equal(core_members, np.flatnonzero(is_core & (labels == label)))
    core_sizes = np.bincount(labels[is_core])
    assert len(core_members) >= 0.95 * core_sizes.max()


def test_a_cloud_without_points_has_no_cluster() -> None:
    """
    No points form no cluster.
    """
    cluster = LargestCluster(
        points=np.empty((0, 3)), neighbourhood_radius=0.02, minimum_neighbours=5
    )

    assert len(cluster.find_members()) == 0


def test_clusters_further_apart_than_the_radius_stay_separate() -> None:
    """
    Of two lines of points with a gap between them, the longer one is the largest
    cluster.
    """
    short_line = np.column_stack([np.arange(20) * 0.01, np.zeros(20), np.ones(20)])
    long_line = np.column_stack([np.arange(30) * 0.01, np.full(30, 0.03), np.ones(30)])
    cluster = LargestCluster(
        points=np.concatenate([short_line, long_line]),
        neighbourhood_radius=0.025,
        minimum_neighbours=3,
    )

    assert np.array_equal(cluster.find_members(), np.arange(20, 50))


# %% statistical outliers


@pytest.mark.parametrize("gpu_is_available", [False, True])
def test_the_inliers_are_those_open3d_keeps(
    basket_points: npt.NDArray[np.float64],
    camera_model: PinholeCameraModel,
    gpu_is_available: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    With and without a GPU the same points are kept as by Open3D.
    """
    if gpu_is_available and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu_is_available)
    cloud = open3d_cloud(basket_points)
    _, expected = cloud.remove_statistical_outlier(nb_neighbors=200, std_ratio=0.5)

    inliers = StatisticalOutliers(
        cloud=cloud,
        camera_model=camera_model,
        neighbour_count=200,
        standard_deviation_ratio=0.5,
    ).inlier_indices()

    assert np.array_equal(inliers, expected)


def test_points_between_pixels_have_no_pixels(
    basket_points: npt.NDArray[np.float64], camera_model: PinholeCameraModel
) -> None:
    """
    A cloud the camera did not measure pixel by pixel is recognised as such.
    """
    moved_points = basket_points + (0.001, 0.0, 0.0)

    assert (
        PointPixels.from_points(points=moved_points, camera_model=camera_model) is None
    )
