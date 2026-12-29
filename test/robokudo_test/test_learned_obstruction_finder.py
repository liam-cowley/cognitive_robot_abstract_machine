"""
Tests for finding obstructions with a neural network, with a stand-in for the trained
one.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from robokudo.annotators.obstruction.learned_finder import LearnedFinder
from semantic_digital_twin.world import World

from .dataset.robot_arm_over_table import ArmOverClothScene

# %% a network whose answer is known


class Blind(torch.nn.Module):
    """
    Never finds anything.
    """

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        :param images: Color images whose fourth channel is white on the robot.
        :return: Two images of zeros.
        """
        return images[:, :2].float() * 0


class BrightOrRobot(torch.nn.Module):
    """
    Takes everything bright for a person, and the robot to be where its joints put it.
    """

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        :param images: Color images whose fourth channel is white on the robot.
        :return: One image of likelihoods for the robot, and one for people.
        """
        images = images.float() / 255
        return torch.cat(
            [images[:, 3:], (images[:, :3].mean(1, keepdim=True) > 0.9).float()], dim=1
        )


def saved(network: torch.nn.Module, *, directory: Path) -> Path:
    """
    :param network: A network.
    :param directory: Where to save it.
    :return: The file it was saved in.
    """
    file = directory / "network.pt2"
    images = torch.zeros(1, 4, 240, 320, dtype=torch.uint8)
    torch.export.save(torch.export.export(network, (images,)), file)
    return file


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    """
    :return: Where a network whose answer is known was saved.
    """
    return saved(BrightOrRobot(), directory=tmp_path)


@pytest.fixture
def scene(perception_world: World) -> ArmOverClothScene:
    """
    :return: An arm over a cloth on a table, posed in RoboKudo's world.
    """
    return ArmOverClothScene(world_frame=perception_world.root)


# %% finding


def test_what_the_network_sees_in_the_image_is_an_obstruction(
    scene: ArmOverClothScene, perception_world: World, model_file: Path
) -> None:
    """
    The bright arm is found at its place in the color image, without a robot in the
    world.
    """
    finder = LearnedFinder(model_file=model_file, robot_finder=None, margin=0)

    is_obstructed = finder.obstructed_pixels(cas=scene.cas(), world=perception_world)

    left, top, right, bottom = scene.arm_region.get_corner_points()
    assert is_obstructed[top + 1 : bottom - 1, left + 1 : right - 1].all()
    is_obstructed[top - 1 : bottom + 1, left - 1 : right + 1] = False
    assert not is_obstructed.any()


def test_the_network_is_told_where_the_joints_put_the_robot(
    scene: ArmOverClothScene, perception_world: World, model_file: Path
) -> None:
    """
    A robot the color image does not show is found by its joints.
    """
    scene.move_arm(robot=scene.spawn_robot(world=perception_world))
    unlit = replace(scene, arm_is_in_view=False)

    is_obstructed = LearnedFinder(model_file=model_file).obstructed_pixels(
        cas=unlit.cas(), world=perception_world
    )

    left, top, right, bottom = scene.arm_region.get_corner_points()
    assert is_obstructed[top:bottom, left:right].all()


def test_the_middle_of_the_robot_is_found_even_if_the_network_misses_it(
    scene: ArmOverClothScene, perception_world: World, tmp_path: Path
) -> None:
    """
    Deep inside the outline the joints tell, there is nothing but the robot.
    """
    scene.move_arm(robot=scene.spawn_robot(world=perception_world))
    finder = LearnedFinder(
        model_file=saved(Blind(), directory=tmp_path), certain_depth=10, margin=0
    )

    is_obstructed = finder.obstructed_pixels(cas=scene.cas(), world=perception_world)

    left, top, right, bottom = scene.arm_region.get_corner_points()
    assert is_obstructed[top + 11 : bottom - 11, left + 11 : right - 11].all()
    is_obstructed[top + 9 : bottom - 9, left + 9 : right - 9] = False
    assert not is_obstructed.any()


def test_a_margin_is_added_around_what_was_found(
    scene: ArmOverClothScene, perception_world: World, model_file: Path
) -> None:
    """
    Pixels right beside an obstruction are taken to show it too.
    """
    tight, wide = (
        LearnedFinder(
            model_file=model_file, robot_finder=None, margin=margin
        ).obstructed_pixels(cas=scene.cas(), world=perception_world)
        for margin in (0, 5)
    )

    assert (
        np.flatnonzero(tight.any(axis=0))[0] - 5
        == (np.flatnonzero(wide.any(axis=0))[0])
    )
