"""
Finding the largest density-based cluster of a point cloud.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# %% grid cells


@dataclass(kw_only=True)
class OccupiedCells:
    """
    The core points of a cloud, grouped by the grid cell they lie in.
    """

    point_indices: npt.NDArray[np.int64]
    """
    The indices of the core points in the cloud, those of one cell next to each other.
    """

    starts: npt.NDArray[np.int64]
    """
    Where the points of each cell start in :attr:`point_indices`.
    """

    ends: npt.NDArray[np.int64]
    """
    Where the points of each cell end in :attr:`point_indices`, exclusive.
    """

    grid_positions: npt.NDArray[np.int64]
    """
    The (x, y, z) position of each cell in the grid.
    """

    @classmethod
    def from_core_points(
        cls,
        *,
        core_indices: npt.NDArray[np.int64],
        grid_positions: npt.NDArray[np.int64],
    ) -> OccupiedCells:
        """
        :param core_indices: The indices of the core points in the cloud.
        :param grid_positions: The (x, y, z) grid position of every point of the cloud.
        :return: The cells the core points lie in.
        """
        core_positions = grid_positions[core_indices]
        flat_positions = np.ravel_multi_index(
            tuple(core_positions.T), tuple(grid_positions.max(axis=0) + 1)
        )
        order = np.argsort(flat_positions, kind="stable")
        starts = np.flatnonzero(np.diff(flat_positions[order], prepend=-1))
        return cls(
            point_indices=core_indices[order],
            starts=starts,
            ends=np.append(starts[1:], len(order)),
            grid_positions=core_positions[order[starts]],
        )

    def __len__(self) -> int:
        """
        :return: The number of cells.
        """
        return len(self.starts)

    def points_in_cell(self, *, cell: int) -> npt.NDArray[np.int64]:
        """
        :param cell: The index of a cell.
        :return: The indices in the cloud of the core points in that cell.
        """
        return self.point_indices[self.starts[cell] : self.ends[cell]]


# %% clustering


@dataclass(kw_only=True)
class LargestCluster:
    """
    Finds the largest cluster DBSCAN separates a point cloud into.

    A point is a core point if enough points lie around it. Core points within the
    neighbourhood radius of each other share a cluster, which other points near one of
    its core points join.
    """

    neighbourhood_radius: float
    """
    How far apart two neighbouring points may lie, in metres.
    """

    minimum_neighbours: int
    """
    How many points, itself included, must lie around a core point.
    """

    representatives_per_cell: int = 8
    """
    How many core points of each grid cell are compared before comparing all of them.
    """

    points: npt.NDArray[np.float64] = field(repr=False)
    """
    The (x, y, z) of each point of the cloud, one point per row.
    """

    def find_members(self) -> npt.NDArray[np.int64]:
        """
        :return: The indices of the points in the largest cluster in ascending order,
            empty if the cloud has no cluster.
        """
        if len(self.points) == 0:
            return np.empty(0, dtype=np.int64)
        grid_positions = self.grid_positions()
        is_core = self.core_points(grid_positions=grid_positions)
        if not is_core.any():
            return np.empty(0, dtype=np.int64)
        cells = OccupiedCells.from_core_points(
            core_indices=np.flatnonzero(is_core), grid_positions=grid_positions
        )
        labels = np.full(len(self.points), -1)
        labels[cells.point_indices] = np.repeat(
            self.cell_labels(cells=cells), cells.ends - cells.starts
        )
        self.label_border_points(labels=labels)
        return np.flatnonzero(labels == np.bincount(labels[labels >= 0]).argmax())

    def grid_positions(self) -> npt.NDArray[np.int64]:
        """
        :return: The grid cell of each point, the cells so small that all points of one
            are neighbours.
        """
        cell_size = np.nextafter(self.neighbourhood_radius, 0.0) / np.sqrt(3.0) * 0.999
        return ((self.points - self.points.min(axis=0)) / cell_size).astype(np.int64)

    def core_points(
        self, *, grid_positions: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.bool_]:
        """
        :param grid_positions: The grid cell of each point.
        :return: Whether each point is a core point.
        """
        _, cell_of_point, cell_sizes = np.unique(
            np.ravel_multi_index(
                tuple(grid_positions.T), tuple(grid_positions.max(axis=0) + 1)
            ),
            return_inverse=True,
            return_counts=True,
        )
        is_core = cell_sizes[cell_of_point] >= self.minimum_neighbours
        uncertain = np.flatnonzero(~is_core)
        if len(uncertain) == 0:
            return is_core
        neighbour_counts = self.search_tree(points=self.points).query_ball_point(
            self.points[uncertain],
            self.neighbourhood_radius,
            return_length=True,
            workers=-1,
        )
        is_core[uncertain] = neighbour_counts >= self.minimum_neighbours
        return is_core

    def cell_labels(self, *, cells: OccupiedCells) -> npt.NDArray[np.int64]:
        """
        :param cells: The cells the core points lie in.
        :return: The label of the cluster each cell belongs to.
        """
        labels = self.labels_from_representatives(cells=cells)
        offsets = cells.grid_positions[:, None] - cells.grid_positions[None]
        # cells further apart hold no neighbours
        first_cells, second_cells = np.nonzero(
            np.triu(np.abs(offsets).max(axis=-1) <= 2, k=1)
            & (labels[:, None] != labels[None])
        )
        for first, second in zip(first_cells, second_cells):
            if labels[first] == labels[second]:
                continue
            distances, _ = cKDTree(self.points[cells.points_in_cell(cell=first)]).query(
                self.points[cells.points_in_cell(cell=second)],
                distance_upper_bound=self.neighbourhood_radius,
            )
            if np.isfinite(distances).any():
                labels[labels == labels[second]] = labels[first]
        return labels

    def labels_from_representatives(
        self, *, cells: OccupiedCells
    ) -> npt.NDArray[np.int64]:
        """
        :param cells: The cells the core points lie in.
        :return: One label per cell, shared by cells of which a few core points show that
            they belong together. Cells with different labels may still do.
        """
        spread = np.linspace(0.0, 1.0, self.representatives_per_cell)
        positions = cells.starts[:, None] + (
            (cells.ends - cells.starts - 1)[:, None] * spread
        ).astype(np.int64)
        cell_of_representative = np.repeat(
            np.arange(len(cells)), self.representatives_per_cell
        )
        neighbours = cell_of_representative[
            cKDTree(self.points[cells.point_indices[positions.ravel()]]).query_pairs(
                self.neighbourhood_radius, output_type="ndarray"
            )
        ]
        _, labels = connected_components(
            coo_matrix(
                (np.ones(len(neighbours)), (neighbours[:, 0], neighbours[:, 1])),
                shape=(len(cells), len(cells)),
            ),
            directed=False,
        )
        return labels

    def label_border_points(self, *, labels: npt.NDArray[np.int64]) -> None:
        """
        Give each point near a core point the label of the nearest one.

        :param labels: The label of each core point, negative for every other point;
            updated in place.
        """
        core_indices = np.flatnonzero(labels >= 0)
        others = np.flatnonzero(labels < 0)
        if len(others) == 0:
            return
        distances, nearest = self.search_tree(points=self.points[core_indices]).query(
            self.points[others],
            distance_upper_bound=self.neighbourhood_radius,
            workers=-1,
        )
        near = np.isfinite(distances)
        labels[others[near]] = labels[core_indices[nearest[near]]]

    @staticmethod
    def search_tree(*, points: npt.NDArray[np.float64]) -> cKDTree:
        """
        :param points: The points to search.
        :return: A search tree that is quick to build, for few searches.
        """
        return cKDTree(points, balanced_tree=False, compact_nodes=False)
