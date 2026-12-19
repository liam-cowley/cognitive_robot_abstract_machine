"""
Tests for garments, the fabrics cloth is made of and the folds a garment lies in.
"""

from __future__ import annotations

# %% Imports

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from semantic_digital_twin.exceptions import NoFieldAcceptsEntity
from semantic_digital_twin.semantic_annotations.qualities.exceptions import (
    QualityOutsideScale,
)
from semantic_digital_twin.semantic_annotations.qualities.quality import (
    ArealDensity,
    BendingStiffness,
    FoldState,
    HoodieFold,
    HoodieFoldState,
    MassDensity,
    PhysicalMeasure,
    PhysicalThickness,
    PhysicsQuality,
    Quality,
    SleevelessTopFold,
    SleevelessTopFoldState,
    StretchStiffness,
    TrousersFold,
    TrousersFoldState,
    TShirtFold,
    TShirtFoldState,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cloth,
    Garment,
    Hoodie,
    SleevelessTop,
    Trousers,
    TShirt,
)
from semantic_digital_twin.world import World

# %% Fixtures


@pytest.fixture
def world() -> World:
    """
    An empty world with a root body to spawn garments into.
    """
    return World.create_with_root_body(root_body_name="root")


# %% Fabric qualities


FABRIC_QUALITY_TYPES = [ArealDensity, StretchStiffness, BendingStiffness]


@pytest.mark.parametrize(
    "quality_type", FABRIC_QUALITY_TYPES, ids=lambda quality_type: quality_type.__name__
)
def test_a_fabric_quality_is_a_physical_measure(
    quality_type: type[PhysicalMeasure],
) -> None:
    """
    How heavy, stretchy and stiff a fabric is are what a cloth simulation reads.
    """
    assert issubclass(quality_type, PhysicalMeasure)
    assert issubclass(quality_type, PhysicsQuality)


@pytest.mark.parametrize(
    "quality_type",
    [*FABRIC_QUALITY_TYPES, MassDensity, PhysicalThickness],
    ids=lambda quality_type: quality_type.__name__,
)
def test_a_physical_measure_of_zero_is_rejected(
    quality_type: type[PhysicalMeasure],
) -> None:
    """
    A physical measure is positive, so zero lies outside its scale.
    """
    with pytest.raises(QualityOutsideScale):
        quality_type(value=Quality.closed_range(lower=0.0, upper=0.0))


@pytest.mark.parametrize(
    "quality, words",
    [
        (
            ArealDensity(value=Quality.closed_range(lower=0.17, upper=0.17)),
            "0.17 kg/m²",
        ),
        (
            StretchStiffness(value=Quality.closed_range(lower=1000.0, upper=1000.0)),
            "1000 N/m",
        ),
        (
            BendingStiffness(value=Quality.closed_range(lower=2.8, upper=2.8)),
            "2.8 N·m/rad",
        ),
    ],
    ids=["areal density", "stretch stiffness", "bending stiffness"],
)
def test_a_fabric_quality_reads_as_its_value_in_its_unit(
    quality: PhysicalMeasure, words: str
) -> None:
    assert str(quality) == words


FABRICS = {
    "cotton": [
        lambda: ArealDensity.cotton,
        lambda: StretchStiffness.cotton,
        lambda: BendingStiffness.cotton,
        lambda: PhysicalThickness.cotton,
    ],
    "linen": [
        lambda: ArealDensity.linen,
        lambda: StretchStiffness.linen,
        lambda: BendingStiffness.linen,
        lambda: PhysicalThickness.linen,
    ],
    "wool": [
        lambda: ArealDensity.wool,
        lambda: StretchStiffness.wool,
        lambda: BendingStiffness.wool,
        lambda: PhysicalThickness.wool,
    ],
    "polyester": [
        lambda: ArealDensity.polyester,
        lambda: StretchStiffness.polyester,
        lambda: BendingStiffness.polyester,
        lambda: PhysicalThickness.polyester,
    ],
    "nylon": [
        lambda: ArealDensity.nylon,
        lambda: StretchStiffness.nylon,
        lambda: BendingStiffness.nylon,
        lambda: PhysicalThickness.nylon,
    ],
    "silk": [
        lambda: ArealDensity.silk,
        lambda: StretchStiffness.silk,
        lambda: BendingStiffness.silk,
        lambda: PhysicalThickness.silk,
    ],
    "knit": [
        lambda: ArealDensity.knit,
        lambda: StretchStiffness.knit,
        lambda: BendingStiffness.knit,
        lambda: PhysicalThickness.knit,
    ],
}

FIBRES = {
    "cotton fibre": lambda: MassDensity.cotton_fibre,
    "flax fibre": lambda: MassDensity.flax_fibre,
    "wool fibre": lambda: MassDensity.wool_fibre,
    "silk fibre": lambda: MassDensity.silk_fibre,
    "polyester fibre": lambda: MassDensity.polyester_fibre,
    "nylon fibre": lambda: MassDensity.nylon_fibre,
}


@pytest.mark.parametrize(
    "material",
    [
        *(quality for qualities in FABRICS.values() for quality in qualities),
        *FIBRES.values(),
    ],
)
def test_a_textile_gives_a_new_quality_on_each_access(material) -> None:
    """
    The quality of a fabric or fibre is new on each access, so that no two cloths made
    of it share one.
    """
    first, second = material(), material()

    assert first == second
    assert first is not second


@pytest.mark.parametrize("fabric", list(FABRICS), ids=list(FABRICS))
def test_every_fabric_has_one_quality_of_each_kind_cloth_has(fabric: str) -> None:
    """
    A fabric states its areal density, stretch and bending stiffness and thickness.
    """
    assert sorted(type(quality()).__name__ for quality in FABRICS[fabric]) == sorted(
        quality_type.__name__
        for quality_type in [*FABRIC_QUALITY_TYPES, PhysicalThickness]
    )


def test_a_cloth_gets_the_qualities_of_its_fabric(world: World) -> None:
    """
    Each quality of a fabric goes to the field of its kind.
    """
    with world.modify_world():
        cloth = Cloth.create_with_new_body_in_world(name="cloth", world=world)
        for quality in FABRICS["wool"]:
            cloth.set_quality(quality=quality())

    assert [
        cloth.areal_density,
        cloth.stretch_stiffness,
        cloth.bending_stiffness,
        cloth.physical_thickness,
    ] == [quality() for quality in FABRICS["wool"]]


def test_a_cloth_starts_without_fabric_qualities(world: World) -> None:
    with world.modify_world():
        cloth = Cloth.create_with_new_body_in_world(name="cloth", world=world)

    assert cloth.qualities == []


# %% Fold states


GARMENT_FOLDS = [
    (TShirt, TShirtFoldState, TShirtFold),
    (Hoodie, HoodieFoldState, HoodieFold),
    (SleevelessTop, SleevelessTopFoldState, SleevelessTopFold),
    (Trousers, TrousersFoldState, TrousersFold),
]


@pytest.mark.parametrize(
    "garment_type, fold_state_type, fold_type",
    GARMENT_FOLDS,
    ids=lambda value: value.__name__,
)
def test_a_garment_lies_in_each_fold_of_its_kind(
    garment_type: type[Garment],
    fold_state_type: type[FoldState],
    fold_type: type,
    world: World,
) -> None:
    """
    Setting the fold state of a garment's kind records the fold it lies in.
    """
    with world.modify_world():
        garment = garment_type.create_with_new_body_in_world(
            name="garment", world=world
        )
    for fold in fold_type:
        with world.modify_world():
            garment.set_quality(quality=fold_state_type(fold=fold))

        assert garment.fold_state.fold is fold


@pytest.mark.parametrize(
    "garment_type",
    [garment_type for garment_type, _, _ in GARMENT_FOLDS],
    ids=lambda garment_type: garment_type.__name__,
)
def test_a_garment_starts_with_its_fold_state_unknown(
    garment_type: type[Garment], world: World
) -> None:
    with world.modify_world():
        garment = garment_type.create_with_new_body_in_world(
            name="garment", world=world
        )

    assert garment.fold_state is None


def test_a_fold_state_without_a_fold_is_unfolded(world: World) -> None:
    """
    A garment lying spread out or crumpled lies in none of the folds of its kind.
    """
    with world.modify_world():
        trousers = Trousers.create_with_new_body_in_world(name="trousers", world=world)
        trousers.set_quality(quality=TrousersFoldState())

    assert trousers.fold_state.fold is None


def test_a_garment_refuses_the_fold_state_of_another_kind(world: World) -> None:
    """
    A T-shirt cannot lie in the fold of trousers.
    """
    with world.modify_world():
        t_shirt = TShirt.create_with_new_body_in_world(name="t_shirt", world=world)

    with pytest.raises(NoFieldAcceptsEntity):
        with world.modify_world():
            t_shirt.set_quality(
                quality=TrousersFoldState(fold=TrousersFold.LEG_OVER_BOTTOM_UP)
            )


@pytest.mark.parametrize(
    "garment_type",
    [garment_type for garment_type, _, _ in GARMENT_FOLDS],
    ids=lambda garment_type: garment_type.__name__,
)
def test_a_garment_is_a_cloth(garment_type: type[Garment]) -> None:
    assert issubclass(garment_type, Garment)
    assert issubclass(garment_type, Cloth)


@pytest.mark.parametrize(
    "fold_state_type",
    [fold_state_type for _, fold_state_type, _ in GARMENT_FOLDS],
    ids=lambda fold_state_type: fold_state_type.__name__,
)
def test_a_fold_state_is_not_a_physics_quality(
    fold_state_type: type[FoldState],
) -> None:
    """
    How a garment is folded describes its shape, which no physics simulation reads as a
    material constant.
    """
    assert issubclass(fold_state_type, Quality)
    assert not issubclass(fold_state_type, PhysicsQuality)


# %% Persistence


def test_the_fold_and_fabric_of_a_garment_survive_the_database(
    world: World, in_memory_session_maker: sessionmaker[Session]
) -> None:
    """
    The fold state and the fabric qualities of a garment survive storing the world and
    loading it back.
    """
    with world.modify_world():
        t_shirt = TShirt.create_with_new_body_in_world(name="t_shirt", world=world)
        t_shirt.set_quality(quality=TShirtFoldState(fold=TShirtFold.TWO_FOLD))
        for quality in FABRICS["cotton"]:
            t_shirt.set_quality(quality=quality())
    stored_world = to_data_access_object(source_object=world)
    with in_memory_session_maker() as session:
        session.add(stored_world)
        session.commit()
        session.expunge_all()
        loaded_world = session.scalar(
            select(type(stored_world))
        ).from_data_access_object()
    [loaded] = loaded_world.get_semantic_annotations_by_type(
        semantic_annotation_type=TShirt
    )

    assert loaded.fold_state.fold is TShirtFold.TWO_FOLD
    assert [
        (quality.value.lower, quality.value.upper)
        for quality in [
            loaded.areal_density,
            loaded.stretch_stiffness,
            loaded.bending_stiffness,
            loaded.physical_thickness,
        ]
    ] == pytest.approx(
        [
            (quality().value.lower, quality().value.upper)
            for quality in FABRICS["cotton"]
        ],
        rel=1e-6,
    )
