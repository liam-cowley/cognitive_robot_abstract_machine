"""
Finds the straight edges of a cloth lying on a table in a color and a depth image, and where a gripper takes them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

# %% edges


@dataclass(kw_only=True)
class ClothEdge:
    """A straight stretch of a cloth's outline, in the table's frame."""

    start: NDArray[np.float64]
    """Its one end on the table, in metres."""
    end: NDArray[np.float64]
    """Its other end on the table, in metres."""
    outward: NDArray[np.float64]
    """The direction of unit length pointing off the cloth, square to the edge."""
    thickness: float
    """How high above the table the cloth stands just inside the edge, in metres: a fold is thicker than a hem."""
    is_hidden: bool
    """Whether something in front of the cloth, such as the arm, ends the view there, so the cloth may reach farther."""

    @property
    def length(self) -> float:
        """Its length, in metres."""
        return float(np.linalg.norm(self.end - self.start))

    def point_level_with(self, *, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        :return: The point of the edge nearest to where the line from `point` square to the edge meets it. Pulled there,
            a cloth whose weight lies around `point` does not turn.
        """
        along = (self.end - self.start) / self.length
        share = float((point - self.start) @ along)
        return self.start + np.clip(share, 0.0, self.length) * along


@dataclass(kw_only=True)
class ClothEdges:
    """The outline of a cloth on a table and the straight edges it is made of."""

    outline: NDArray[np.float64]
    """The outline's points on the table, in metres."""
    middle: NDArray[np.float64]
    """The middle of the area the cloth covers."""
    edges: list[ClothEdge]
    """The straight edges, in the outline's order."""
    hidden: NDArray[np.float64]
    """The outline's points where something in front of the cloth ends the view, one row each."""
    tolerance: float
    """How far, in metres, the outline may stray from the edges."""

    def side_point(
        self, *, direction: NDArray[np.float64]
    ) -> NDArray[np.float64] | None:
        """
        :param direction: Where to go from the cloth's middle, of unit length.
        :return: The point where the cloth ends there, or None if it may reach farther out of view.
        """
        square = np.array([-direction[1], direction[0]])

        def reach_level_with_middle(points: NDArray[np.float64]) -> float:
            """:return: How far the points level with the middle reach, minus infinity if there are none."""
            offsets = points - self.middle
            level = np.abs(offsets @ square) < self.tolerance
            return float((offsets[level] @ direction).max(initial=-np.inf))

        reach = reach_level_with_middle(self.outline)
        if reach_level_with_middle(self.hidden) > reach - self.tolerance:
            return None
        return self.middle + reach * direction

    def outermost_edge(
        self, *, direction: NDArray[np.float64], largest_turn: float = np.pi / 4
    ) -> ClothEdge | None:
        """
        :param direction: Where the edge is to face, of unit length.
        :param largest_turn: How far, in radians, it may be turned from there.
        :return: The visible edge lying farthest in that direction, or None if none faces there or it is hidden.
        """
        facing = [
            edge
            for edge in self.edges
            if edge.outward @ direction >= np.cos(largest_turn)
        ]
        outermost = max(
            facing,
            key=lambda edge: (edge.start + edge.end) @ direction,
            default=None,
        )
        if outermost is None or outermost.is_hidden:
            return None
        reached = max(outermost.start @ direction, outermost.end @ direction)
        if (self.hidden @ direction).max(initial=-np.inf) > reached - self.tolerance:
            return None
        return outermost


# %% detection


@dataclass(kw_only=True)
class ClothEdgeDetector:
    """Finds a cloth's edges from which pixels show the cloth and where these lie on the table."""

    cell_size: float = 0.003
    """The size of a cell of the map of the table the outline is traced on, in metres."""
    largest_gap: float = 0.015
    """Gaps in the cloth up to this wide, where the camera cannot look, are closed, in metres."""
    straightness: float = 0.012
    """How far, in metres, the outline may stray from a straight edge."""
    shortest_edge: float = 0.05
    """The shortest edge a gripper can take, in metres."""
    inside: float = 0.015
    """How far inside an edge its thickness is measured, in metres."""
    occluder_distance: float = 0.05
    """How much nearer to the camera than the cloth beside it something is that hides the cloth, in metres."""
    hidden_share: float = 0.3
    """From which share of its length on an edge counts as hidden."""

    def cloth_mask(
        self, *, image: NDArray[np.uint8], box: tuple[float, float, float, float]
    ) -> NDArray[np.bool_]:
        """:return: Which pixels of the image show the cloth that fills most of the box."""
        whole = np.zeros(image.shape[:2], bool)
        x, y, w, h = (int(round(value)) for value in box)
        margin = max(w, h) // 5
        left, top = max(x - margin, 0), max(y - margin, 0)
        cut_out = (slice(top, y + h + margin), slice(left, x + w + margin))
        image = np.ascontiguousarray(image[cut_out])
        height, width = image.shape[:2]
        x, y = x - left, y - top
        x, y = max(x, 1), max(y, 1)
        w, h = min(w, width - x - 1), min(h, height - y - 1)
        labels = np.zeros((height, width), np.uint8)
        background, foreground = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(
            cv2.GaussianBlur(image, (3, 3), 0),
            labels,
            (x, y, w, h),
            background,
            foreground,
            4,
            cv2.GC_INIT_WITH_RECT,
        )
        cloth = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        _, regions, statistics, _ = cv2.connectedComponentsWithStats(cloth)
        areas = statistics[1:, cv2.CC_STAT_AREA]
        if len(areas) == 0:
            return whole
        whole[cut_out] = regions == 1 + int(areas.argmax())
        return whole

    def hidden_outline(
        self, *, cloth: NDArray[np.bool_], depth: NDArray[np.float64]
    ) -> NDArray[np.bool_]:
        """:return: Which pixels of the cloth border on something in front of it."""
        kernel = np.ones((5, 5), np.uint8)
        nearest_beside = cv2.erode(
            np.where(cloth, np.inf, depth).astype(np.float32), kernel
        )
        return cloth & (nearest_beside < depth - self.occluder_distance)

    def find_edges(
        self,
        *,
        cloth: NDArray[np.bool_],
        depth: NDArray[np.float64],
        table_points: NDArray[np.float64],
    ) -> ClothEdges | None:
        """
        :param cloth: Which pixels show the cloth.
        :param depth: How far from the camera each pixel's point lies, in metres.
        :param table_points: Where each pixel's point lies: along the table, out from it and above it, in metres.
        :return: The cloth's outline and edges, or None if no cloth covers the table.
        """
        if not cloth.any():
            return None
        points = table_points[cloth]
        hidden = table_points[self.hidden_outline(cloth=cloth, depth=depth)][:, :2]
        margin = 4 * self.largest_gap
        origin = points[:, :2].min(0) - margin
        cells = ((points[:, :2] - origin) / self.cell_size).astype(int)
        columns, rows = cells.max(0) + 1 + int(margin / self.cell_size)
        covered = np.zeros((rows, columns), np.uint8)
        covered[cells[:, 1], cells[:, 0]] = 1
        heights = np.full((rows, columns), np.nan)
        order = np.argsort(points[:, 2])
        heights[cells[order, 1], cells[order, 0]] = points[order, 2]
        size = 2 * int(self.largest_gap / self.cell_size / 2) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        covered = cv2.morphologyEx(covered, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            covered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return None
        middle = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        corners = cv2.approxPolyDP(contour, self.straightness / self.cell_size, True)
        corners = corners[:, 0].astype(float)
        edges = [
            self.measured_edge(
                start=start,
                end=end,
                contour=contour,
                heights=heights,
                origin=origin,
                hidden=hidden,
            )
            for start, end in zip(corners, np.roll(corners, -1, axis=0))
            if np.linalg.norm(end - start) * self.cell_size >= self.shortest_edge
        ]
        return ClothEdges(
            outline=(contour[:, 0] + 0.5) * self.cell_size + origin,
            middle=(middle + 0.5) * self.cell_size + origin,
            edges=edges,
            hidden=hidden,
            tolerance=self.straightness,
        )

    def measured_edge(
        self,
        *,
        start: NDArray[np.float64],
        end: NDArray[np.float64],
        contour: NDArray[np.int32],
        heights: NDArray[np.float64],
        origin: NDArray[np.float64],
        hidden: NDArray[np.float64],
    ) -> ClothEdge:
        """:return: The edge between two corners of the outline, all given in cells of the map."""
        along = (end - start) / np.linalg.norm(end - start)
        outward = np.array([along[1], -along[0]])
        middle = (start + end) / 2
        if (
            cv2.pointPolygonTest(contour, tuple((middle + 3 * outward).tolist()), False)
            > 0
        ):
            outward = -outward
        shares = np.linspace(0.1, 0.9, 25)[:, None]
        within = start + shares * (end - start) - outward * self.inside / self.cell_size
        column, row = within.round().astype(int).T
        column = column.clip(0, heights.shape[1] - 1)
        row = row.clip(0, heights.shape[0] - 1)
        measured = heights[row, column]
        known = measured[~np.isnan(measured)]
        on_edge = (start + shares * (end - start) + 0.5) * self.cell_size + origin
        distances = np.linalg.norm(on_edge[:, None] - hidden[None], axis=2)
        near_hidden = distances.min(axis=1, initial=np.inf) < self.straightness
        return ClothEdge(
            start=(start + 0.5) * self.cell_size + origin,
            end=(end + 0.5) * self.cell_size + origin,
            outward=outward,
            thickness=float(np.median(known)) if len(known) else 0.0,
            is_hidden=bool(near_hidden.mean() >= self.hidden_share),
        )
