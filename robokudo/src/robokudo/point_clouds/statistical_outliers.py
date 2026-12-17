"""
Finding the statistical outliers of a point cloud measured by a depth camera.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import open3d
import torch
from scipy.spatial import cKDTree

from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel

# %% pixels


@dataclass(kw_only=True)
class PointPixels:
    """
    The depth image pixel each point of a cloud was measured at.
    """

    columns: npt.NDArray[np.int64]
    """
    The column of each point's pixel.
    """

    rows: npt.NDArray[np.int64]
    """
    The row of each point's pixel.
    """

    @classmethod
    def from_points(
        cls,
        *,
        points: npt.NDArray[np.float64],
        camera_model: PinholeCameraModel,
        tolerance: float = 0.01,
    ) -> PointPixels | None:
        """
        :param points: The (x, y, z) of each point in the camera's optical frame.
        :param camera_model: The projection of the depth image.
        :param tolerance: How far from the center of a pixel a point may project to, in
            pixels.
        :return: The pixel of each point, or ``None`` if the cloud is not made of at most
            one measurement per pixel.
        """
        depths = points[:, 2]
        if not (depths > 0.0).all():
            return None
        resolution = camera_model.image_resolution
        columns = points[:, 0] / depths * camera_model.focal_length_x + float(
            camera_model.principal_point.x
        )
        rows = points[:, 1] / depths * camera_model.focal_length_y + float(
            camera_model.principal_point.y
        )
        pixels = cls(
            columns=np.rint(columns).astype(np.int64),
            rows=np.rint(rows).astype(np.int64),
        )
        if (
            max(
                np.abs(columns - pixels.columns).max(),
                np.abs(rows - pixels.rows).max(),
            )
            > tolerance
        ):
            return None
        if min(pixels.columns.min(), pixels.rows.min()) < 0:
            return None
        if (
            pixels.columns.max() >= resolution.width
            or pixels.rows.max() >= resolution.height
        ):
            return None
        flat_pixels = pixels.rows * resolution.width + pixels.columns
        if np.bincount(flat_pixels).max() > 1:
            return None
        return pixels


# %% outliers


@dataclass(kw_only=True)
class StatisticalOutliers:
    """
    Separates the points of a cloud that lie unusually far from their neighbours from
    the rest, as :meth:`open3d.geometry.PointCloud.remove_statistical_outlier` does.
    """

    cloud: open3d.geometry.PointCloud = field(repr=False)
    """
    The point cloud, in the optical frame of the camera that measured it.
    """

    camera_model: PinholeCameraModel
    """
    The projection of the depth image the cloud was made from.
    """

    neighbour_count: int
    """
    How many of the nearest points, itself included, are the neighbours of a point.
    """

    standard_deviation_ratio: float
    """
    How many standard deviations above the mean of all points the mean distance of a
    point to its neighbours may lie.
    """

    window_half_widths: tuple[int, ...] = (10, 20)
    """
    Up to how many pixels away neighbours are searched on the GPU, tried in turn.
    """

    distances_per_batch: int = 2**24
    """
    How many distances are held in the memory of the GPU at once.
    """

    def inlier_indices(self) -> npt.NDArray[np.int64]:
        """
        :return: The indices of the points that are no outliers, in ascending order.
        """
        points = np.asarray(self.cloud.points)
        pixels = None
        if torch.cuda.is_available() and len(points) > self.neighbour_count:
            pixels = PointPixels.from_points(
                points=points, camera_model=self.camera_model
            )
        if pixels is None:
            _, inliers = self.cloud.remove_statistical_outlier(
                nb_neighbors=self.neighbour_count,
                std_ratio=self.standard_deviation_ratio,
            )
            return np.asarray(inliers, dtype=np.int64)
        distances = self.mean_neighbour_distances(points=points, pixels=pixels)
        threshold = distances.mean() + self.standard_deviation_ratio * distances.std(
            ddof=1
        )
        return np.flatnonzero((distances > 0.0) & (distances < threshold))

    def mean_neighbour_distances(
        self, *, points: npt.NDArray[np.float64], pixels: PointPixels
    ) -> npt.NDArray[np.float64]:
        """
        :param points: The (x, y, z) of each point.
        :param pixels: The pixel of each point.
        :return: The mean distance of each point to its neighbours, in metres.
        """
        border = max(self.window_half_widths)
        resolution = self.camera_model.image_resolution
        stride = resolution.width + 2 * border
        gpu_points = torch.from_numpy(points.astype(np.float32)).cuda()
        columns = torch.from_numpy(pixels.columns).cuda()
        rows = torch.from_numpy(pixels.rows).cuda()
        flat_pixels = (rows + border) * stride + columns + border
        image = torch.full(
            (stride * (resolution.height + 2 * border), 3), torch.inf, device="cuda"
        )
        image[flat_pixels] = gpu_points

        means = torch.zeros(len(points), device="cuda")
        remaining = torch.arange(len(points), device="cuda")
        for half_width in self.window_half_widths:
            window = torch.arange(-half_width, half_width + 1, device="cuda")
            offsets = (window[:, None] * stride + window).reshape(-1)
            reach = self.distance_to_window_border(
                points=gpu_points, columns=columns, rows=rows, half_width=half_width
            )
            unfinished = []
            for batch in remaining.split(self.distances_per_batch // len(offsets)):
                squared_distances = (
                    (image[flat_pixels[batch][:, None] + offsets])
                    .sub_(gpu_points[batch][:, None])
                    .square_()
                    .sum(dim=-1)
                )
                nearest = torch.topk(
                    squared_distances, self.neighbour_count, largest=False, sorted=False
                ).values.sqrt_()
                means[batch] = nearest.mean(dim=1)
                unfinished.append(batch[~(nearest.amax(dim=1) < reach[batch])])
            remaining = torch.cat(unfinished)
        distances = means.double().cpu().numpy()
        searched_everywhere = remaining.cpu().numpy()
        if len(searched_everywhere) > 0:
            neighbour_distances, _ = cKDTree(
                points, balanced_tree=False, compact_nodes=False
            ).query(points[searched_everywhere], k=self.neighbour_count, workers=-1)
            distances[searched_everywhere] = neighbour_distances.mean(axis=1)
        return distances

    def distance_to_window_border(
        self,
        *,
        points: torch.Tensor,
        columns: torch.Tensor,
        rows: torch.Tensor,
        half_width: int,
        rounding_margin: float = 0.9999,
    ) -> torch.Tensor:
        """
        :param points: The (x, y, z) of each point.
        :param columns: The column of each point's pixel.
        :param rows: The row of each point's pixel.
        :param half_width: How many pixels the window around each pixel reaches.
        :param rounding_margin: The share of the distance kept to allow for rounding.
        :return: A distance from each point that no point measured outside its window
            is closer than, in metres.
        """
        model = self.camera_model
        reach = torch.full_like(points[:, 2], torch.inf)
        for pixel, focal_length, center in (
            (columns, model.focal_length_x, float(model.principal_point.x)),
            (rows, model.focal_length_y, float(model.principal_point.y)),
        ):
            for step in (-half_width - 1, half_width + 1):
                slope = (pixel + step - center) / focal_length
                # the distance to the plane through the camera along that pixel line
                reach = torch.minimum(
                    reach,
                    points[:, 2]
                    * abs(step)
                    / focal_length
                    / torch.sqrt(1.0 + slope.square()),
                )
        return reach * rounding_margin
