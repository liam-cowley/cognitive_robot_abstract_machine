"""
Tests for the HSR performing the Doing Laundry challenge of the RoboCup@Home rulebook,
in MuJoCo: folding the T-shirt on the folding table, opening the washing machine and
laying the T-shirt in it on the table.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Point3
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    TShirt,
    TShirtLandmarkPosition,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

from ..pytest_environment import runs_in_continuous_integration

# %% the demo, loaded from its folder


@pytest.fixture(scope="module")
def challenge() -> ModuleType:
    """
    The Doing Laundry challenge's module, its folder put on the path for the modules it
    imports.
    """
    folder = (
        Path(__file__).parents[2]
        / "coraplex"
        / "demos"
        / "coraplex_laundry_basket_demo"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            "doing_laundry_challenge", folder / "doing_laundry_challenge.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


@pytest.fixture
def demonstration(challenge: ModuleType):
    """
    The challenge as it is set up by default, not run.
    """
    return challenge.DoingLaundryChallengeDemonstration(headless=True)


@pytest.fixture
def world_with_flat_t_shirt(demonstration) -> tuple[World, TShirt]:
    """
    A world holding the T-shirt lying flat on the folding table, each of its landmarks
    where the challenge's landmark layout puts it.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName("root"))
        world.add_body(root)
        body = Body(name=PrefixedName("flat_t_shirt"))
        world.add_connection(FixedConnection(parent=root, child=body))
        t_shirt = TShirt(root=body)
        world.add_semantic_annotation(t_shirt)
    scale = demonstration.t_shirt_scale
    with world.modify_world():
        t_shirt.update_landmark_positions(
            landmark_positions=[
                TShirtLandmarkPosition(
                    landmark=landmark,
                    position=Point3(
                        *(
                            demonstration.flat_t_shirt_pose
                            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                                x=x * scale, y=y * scale
                            )
                        ).to_np()[:3, 3],
                        reference_frame=world.root,
                    ),
                )
                for landmark, (
                    x,
                    y,
                ) in demonstration.t_shirt_landmark_layout.positions.items()
            ]
        )
    return world, t_shirt


# %% reaching the T-shirt on the folding table


def test_every_fold_move_on_the_flat_t_shirt_is_reached_from_one_long_side(
    demonstration, world_with_flat_t_shirt
):
    """
    Planned on the T-shirt lying flat, every move of the folding grasps and lays down
    its point within the arm's reach from the long side of the table nearest both.
    """
    world, t_shirt = world_with_flat_t_shirt

    for stage in demonstration.folding_style.stages:
        for move in stage.moves:
            grasped = move.grasped.world_position(t_shirt=t_shirt)
            target = move.target(t_shirt=t_shirt)
            edge = demonstration.reaching_edge(points=[grasped, target])
            for point in (grasped, target):
                standing_pose = demonstration.reaching_pose(
                    world=world, points=[point], edge=edge
                )
                assert demonstration.reaches(
                    standing_pose=standing_pose, points=[point]
                )


def test_the_flat_t_shirt_lies_within_the_folding_table(demonstration):
    """
    The T-shirt is laid out across the folding table with its outline inside the table's
    top, so nothing of it hangs over an edge.
    """
    lowest, highest = demonstration.t_shirt_bounds
    corners = [
        Point3(
            *(
                demonstration.flat_t_shirt_pose
                @ HomogeneousTransformationMatrix.from_xyz_rpy(x=x, y=y)
            ).to_np()[:3, 3]
        )
        for x in (lowest[0], highest[0])
        for y in (lowest[1], highest[1])
    ]

    assert all(demonstration.lies_on_folding_table(point=corner) for corner in corners)


def test_a_point_near_a_long_side_is_reached_from_that_side(challenge, demonstration):
    """
    The robot reaches a point from the long side of the folding table it lies nearest.
    """
    near_positive_y = Point3(
        *(
            demonstration.folding_table_pose
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                y=demonstration.folding_table_scale.y / 4
            )
        ).to_np()[:3, 3]
    )

    assert (
        demonstration.reaching_edge(points=[near_positive_y])
        is challenge.FoldingTableEdge.POSITIVE_Y_SIDE
    )


def test_the_robot_stands_back_from_a_point_near_the_edge(challenge, demonstration):
    """
    For a point near the edge the robot stands as far from it as it pinches best, and
    for one far in it stands no further from the edge than it has to.
    """
    edge = challenge.FoldingTableEdge.NEGATIVE_Y_SIDE
    half_width = demonstration.folding_table_scale.y / 2
    at_the_edge, far_in = (
        Point3(
            *(
                demonstration.folding_table_pose
                @ HomogeneousTransformationMatrix.from_xyz_rpy(
                    y=-half_width + distance_from_edge
                )
            ).to_np()[:3, 3]
        )
        for distance_from_edge in (0.0, half_width)
    )

    standing_at_the_edge, standing_far_in = (
        demonstration.table_standing_position(points=[point], edge=edge)
        for point in (at_the_edge, far_in)
    )

    assert -standing_at_the_edge[1] - half_width == pytest.approx(
        demonstration.pinching_distance
    )
    assert -standing_far_in[1] - half_width == pytest.approx(
        demonstration.reaching_distance
    )


def test_a_fold_point_sunk_below_the_table_top_is_raised_onto_it(demonstration):
    """
    A point of the cloth that sank into the folding table is moved up onto its top,
    and one lying on the cloth above the top stays where it is.
    """
    table_top = demonstration.folding_table_scale.z
    sunk = Point3(1.0, 2.0, table_top - 0.02)
    above = Point3(1.0, 2.0, table_top + 0.02)

    assert demonstration.raised_to_table_top(point=sunk).to_np()[:3].tolist() == [
        1.0,
        2.0,
        table_top,
    ]
    assert demonstration.raised_to_table_top(point=above).to_np()[:3].tolist() == (
        above.to_np()[:3].tolist()
    )


# %% planning the moves of a stage


@pytest.fixture
def sliding_cloth_folding(challenge: ModuleType, world_with_flat_t_shirt):
    """
    The challenge recording the fold moves it would make instead of making them, the
    T-shirt sliding along the table by the same distance with each move.
    """
    world, t_shirt = world_with_flat_t_shirt

    @dataclass(kw_only=True)
    class FoldMovesOnSlidingCloth(challenge.DoingLaundryChallengeDemonstration):
        """
        Records each fold move as the points it grasps and lays down, and slides every
        landmark of the T-shirt by :attr:`slide` once it has.
        """

        slide: float = 0.03
        """
        How far along the x-axis the T-shirt slides with each move, in metres.
        """

        moves: list[tuple[Point3, Point3]] = field(default_factory=list)
        """
        The grasped point and the target of each fold move, in order.
        """

        def observe_landmarks(self, *, t_shirt: TShirt) -> None:
            """
            Keep the landmarks where :meth:`build_fold_move` left them.
            """

        def execute_statechart(self, world: World, build_statechart) -> None:
            """
            Build the statechart without running it.
            """
            build_statechart(None)

        def build_fold_move(
            self,
            *,
            context: None,
            t_shirt: TShirt,
            grasped: Point3,
            target: Point3,
        ) -> None:
            """
            Record the move and slide the T-shirt.
            """
            self.moves.append((grasped, target))
            with world.modify_world():
                t_shirt.update_landmark_positions(
                    landmark_positions=[
                        TShirtLandmarkPosition(
                            landmark=known.landmark,
                            position=Point3(
                                known.position.x + self.slide,
                                known.position.y,
                                known.position.z,
                                reference_frame=world.root,
                            ),
                        )
                        for known in t_shirt.landmark_positions
                    ]
                )

    return FoldMovesOnSlidingCloth(headless=True), world, t_shirt


def test_every_move_of_a_stage_lays_its_landmark_where_the_stage_began_with(
    sliding_cloth_folding,
):
    """
    A later move of a stage lays its landmark where the landmarks put it when the stage
    began, though the earlier moves shifted them, and grasps it where it lies now.
    """
    folding, world, t_shirt = sliding_cloth_folding
    [stage, *_] = folding.folding_style.stages
    planned_at_the_start = [
        folding.raised_to_table_top(point=move.target(t_shirt=t_shirt)).to_np()[:3]
        for move in stage.moves
    ]
    [_, second_move] = stage.moves
    second_grasped_at_the_start = second_move.grasped.world_position(
        t_shirt=t_shirt
    ).to_np()[:3]

    folding.fold_stage(world=world, t_shirt=t_shirt, stage=stage)

    [(_, first_target), (second_grasped, second_target)] = folding.moves
    np.testing.assert_allclose(
        [first_target.to_np()[:3], second_target.to_np()[:3]], planned_at_the_start
    )
    np.testing.assert_allclose(
        second_grasped.to_np()[:3],
        second_grasped_at_the_start + [folding.slide, 0.0, 0.0],
    )


def test_a_landmark_already_where_its_stage_lays_it_is_left_alone(
    sliding_cloth_folding,
):
    """
    A move whose landmark lies within the pinch radius of where its stage lays it is
    not made: one lying on the crease the stage folds over stays where it is.
    """
    folding, world, t_shirt = sliding_cloth_folding
    [stage, *_] = folding.folding_style.stages
    [first_move, second_move] = stage.moves
    [second_landmark] = second_move.grasped.landmarks
    on_the_crease = second_move.placement.start.world_position(t_shirt=t_shirt)
    with world.modify_world():
        t_shirt.update_landmark_positions(
            landmark_positions=[
                known
                if known.landmark is not second_landmark
                else TShirtLandmarkPosition(
                    landmark=second_landmark, position=on_the_crease
                )
                for known in t_shirt.landmark_positions
            ]
        )
    folding.slide = 0.0

    folding.fold_stage(world=world, t_shirt=t_shirt, stage=stage)

    [(grasped, _)] = folding.moves
    np.testing.assert_allclose(
        grasped.to_np()[:3],
        first_move.grasped.world_position(t_shirt=t_shirt).to_np()[:3],
    )


# %% finding the landmarks on the cloth


def test_each_landmark_is_found_at_the_vertex_nearest_it(demonstration):
    """
    Each landmark of the layout is given the vertex of the cloth lying nearest it.
    """
    layout = demonstration.t_shirt_landmark_layout
    scale = 0.5
    landmarks = list(layout.positions)
    vertices = np.array(
        [[x * scale, y * scale, 0.0] for x, y in layout.positions.values()]
    )
    shuffled = vertices[::-1] + 0.001

    vertex_of_landmark = layout.landmark_vertices(
        garment_P_vertices=shuffled, scale=scale
    )

    assert vertex_of_landmark == {
        landmark: len(landmarks) - 1 - index for index, landmark in enumerate(landmarks)
    }


# %% scoring the run


@pytest.fixture
def two_squares() -> tuple[np.ndarray, np.ndarray]:
    """
    Two squares of 10 cm side by side, as vertices lying flat and triangles.
    """
    flat = np.array(
        [[x, y, 0.0] for y in (0.0, 0.1) for x in (0.0, 0.1, 0.2)], dtype=float
    )
    faces = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    return flat, faces


def test_a_garment_folded_in_half_covers_half_its_area_as_a_rectangle(
    challenge, two_squares
):
    """
    Folding the right square onto the left one halves the area the garment covers and
    leaves it a rectangle, one layer higher.
    """
    flat, faces = two_squares
    layer = 0.005
    folded = flat.copy()
    folded[[2, 5]] = [[0.0, 0.0, layer], [0.0, 0.1, layer]]
    scoring = challenge.FoldScoring()

    measurement = scoring.measure(
        flat=flat, folded=folded, faces=faces, table_height=0.0
    )

    assert measurement.footprint_area_ratio == pytest.approx(0.5, abs=0.03)
    assert measurement.rectangularity == pytest.approx(1.0, abs=0.03)
    assert measurement.height == pytest.approx(layer)


def test_a_garment_left_flat_is_unfolded(challenge, two_squares):
    """
    A garment covering all the area it covered lying flat is not folded at all.
    """
    flat, faces = two_squares
    scoring = challenge.FoldScoring()

    measurement = scoring.measure(flat=flat, folded=flat, faces=faces, table_height=0.0)

    assert scoring.band(measurement=measurement) is challenge.FoldingScoreBand.UNFOLDED


@pytest.mark.parametrize(
    "least_rectangularity, flat, band_name",
    [
        (lambda scoring: scoring.neat_rectangularity, True, "NEAT"),
        (lambda scoring: scoring.neat_rectangularity, False, "MOSTLY_ALIGNED"),
        (lambda scoring: scoring.aligned_rectangularity, True, "MOSTLY_ALIGNED"),
        (lambda scoring: scoring.basic_rectangularity, True, "BASIC"),
    ],
)
def test_a_fold_is_banded_by_how_rectangular_and_flat_it_lies(
    challenge, least_rectangularity, flat, band_name
):
    """
    A folded garment falls in the band whose least rectangularity it reaches, and in the
    neat band only while it lies flat.
    """
    scoring = challenge.FoldScoring()
    flat_height = scoring.layers * scoring.flat_height_per_layer
    measurement = challenge.FoldMeasurement(
        footprint_area_ratio=scoring.largest_folded_area_ratio,
        rectangularity=least_rectangularity(scoring),
        height=flat_height if flat else 2 * flat_height,
    )

    assert (
        scoring.band(measurement=measurement) is challenge.FoldingScoreBand[band_name]
    )


def point_on_folding_table(demonstration, *, x: float, z: float = 0.0) -> Point3:
    """
    :param demonstration: The challenge.
    :param x: How far along the folding table the point lies from its middle.
    :param z: How high above the table's top the point lies.
    :return: The point on the folding table's long axis.
    """
    return Point3(
        *(
            demonstration.folding_table_pose
            @ HomogeneousTransformationMatrix.from_xyz_rpy(
                x=x, z=demonstration.folding_table_scale.z + z
            )
        ).to_np()[:3, 3]
    )


def test_a_garment_beside_the_folding_table_does_not_lie_on_it(demonstration):
    """
    A point counts as on the folding table above its top, not beyond its end.
    """
    beyond_the_end = demonstration.folding_table_scale.x / 2 + 0.01

    assert demonstration.lies_on_folding_table(
        point=point_on_folding_table(demonstration, x=0.0, z=0.01)
    )
    assert not demonstration.lies_on_folding_table(
        point=point_on_folding_table(demonstration, x=beyond_the_end, z=0.01)
    )


def test_a_piece_laid_on_the_folded_t_shirt_leaves_no_room_to_fold(demonstration):
    """
    A piece laid closer to the folded T-shirt than half the length the T-shirt spans
    lying flat has no room to be folded, and one laid further away has.
    """
    (_, lowest_y, _), (_, highest_y, _) = demonstration.t_shirt_bounds
    flat_half_length = (highest_y - lowest_y) / 2
    folded = [point_on_folding_table(demonstration, x=0.0)]

    assert not demonstration.leaves_room_to_fold(
        point=point_on_folding_table(demonstration, x=0.9 * flat_half_length),
        folded=folded,
    )
    assert demonstration.leaves_room_to_fold(
        point=point_on_folding_table(demonstration, x=1.1 * flat_half_length),
        folded=folded,
    )


def test_a_run_over_the_time_limit_scores_nothing(challenge):
    """
    The points count only for a run that ends within the challenge's time limit.
    """
    score_sheet = challenge.DoingLaundryScoreSheet()
    outcome = challenge.DoingLaundryOutcome(
        fold=challenge.FoldMeasurement(
            footprint_area_ratio=0.25, rectangularity=1.0, height=0.0
        ),
        fold_band=challenge.FoldingScoreBand.NEAT,
        door_angle=math.pi / 2,
        door_opened=True,
        t_shirt_taken_out=True,
        t_shirt_on_folding_table=True,
        additional_piece_prepared=True,
        duration=score_sheet.time_limit,
    )
    within_time = outcome.points(score_sheet=score_sheet)
    outcome.duration = score_sheet.time_limit + 1.0

    assert within_time == (
        score_sheet.folding_the_flattened_t_shirt
        + score_sheet.preparing_an_additional_piece
        + score_sheet.opening_the_washing_machine_door
        + score_sheet.removing_clothes_from_the_washing_machine
    )
    assert outcome.points(score_sheet=score_sheet) == 0.0


# %% the washing machine in MuJoCo


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
@pytest.mark.skipif(
    not HSRB.is_description_installed(),
    reason="The description of the HSR is not installed",
)
def test_the_t_shirt_in_the_washing_machine_is_laid_on_the_folding_table(challenge):
    """
    The robot opens the washing machine's door, takes the T-shirt out of its drum and
    lays it on the folding table.
    """

    class WashingMachineOnly(challenge.DoingLaundryChallengeDemonstration):
        """
        The challenge without folding the T-shirt on the folding table.
        """

        def fold_flat_t_shirt(self, *, world: World) -> None:
            """
            Fold nothing.
            """

    demonstration = WashingMachineOnly(headless=True)
    demonstration.run()
    outcome = demonstration.outcome

    assert outcome.door_opened
    assert outcome.t_shirt_taken_out
    assert outcome.t_shirt_on_folding_table
