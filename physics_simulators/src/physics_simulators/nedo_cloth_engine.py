"""
Cloth simulated by NeDO, a solver on the GPU that learned to minimize the energy of
deforming cloth: https://github.com/zhojyu/nedo.

.. note:: Importing this module requires the ``nedo`` package, which nothing else in
    ``physics_simulators`` needs.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy
import torch
import trimesh
import warp
from nedo.collision import BodyContactQuery
from nedo.config import (
    Material,
    PhysicsConfig,
    SolverConfig,
    inference_weights,
    load_checkpoint,
)
from nedo.energy import Energy
from nedo.energy.contact import (
    _cross_contact_pair,
    contact_potential,
    friction_work,
)
from nedo.model import Model, ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import BodyContact, ContactPlanes, Control, State
from nedo.warp_utils import warp_stream
from krrood.patterns.called_positionally import called_positionally
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from typing_extensions import Any

from physics_simulators.cloth_engine import BodyLoad, ClothEngine
from physics_simulators.exceptions import (
    ClothPassesThroughItselfError,
    ClothSimulationDivergedError,
    ColliderWithoutSurfaceError,
)

# %% what pushes the cloth


@dataclass(eq=False, kw_only=True)
class SceneColliders:
    """
    The surfaces of geoms that cloth can touch, as triangles.
    """

    geom_ids: NDArray[numpy.int64]
    """
    The id of each geom.
    """

    vertices: NDArray[numpy.float64]
    """
    The vertices of every surface, each in the frame of its geom.
    """

    vertex_owners: NDArray[numpy.int64]
    """
    For each vertex, which of :attr:`geom_ids` it belongs to.
    """

    triangles: NDArray[numpy.int64]
    """
    The indices of each triangle's vertices.
    """

    @classmethod
    def from_geoms(
        cls, *, model: mujoco.MjModel, geom_ids: NDArray[numpy.int64]
    ) -> SceneColliders:
        """
        :param model: The model of the scene.
        :param geom_ids: The ids of the geoms.
        :return: The surfaces of these geoms.
        """
        surfaces = [cls._surface_of(model=model, geom_id=index) for index in geom_ids]
        vertex_counts = [len(surface.vertices) for surface in surfaces]
        first_vertices = numpy.cumsum([0, *vertex_counts])
        return cls(
            geom_ids=geom_ids,
            vertices=numpy.concatenate(
                [numpy.empty((0, 3)), *(surface.vertices for surface in surfaces)]
            ),
            vertex_owners=numpy.repeat(numpy.arange(len(geom_ids)), vertex_counts),
            triangles=numpy.concatenate(
                [
                    numpy.empty((0, 3), dtype=numpy.int64),
                    *(
                        surface.faces + first_vertex
                        for surface, first_vertex in zip(surfaces, first_vertices)
                    ),
                ]
            ),
        )

    def distances(
        self, *, points: NDArray[numpy.float64], poses: NDArray[numpy.float64]
    ) -> NDArray[numpy.float64]:
        """
        :param points: Points in the world.
        :param poses: Of each of :attr:`geom_ids` the rotation, row by row, followed by
            the position.
        :return: How far each geom is from the closest of the points, in metres,
            negative for one that contains a point. Beside an edge or a corner it is
            less than the true distance.
        """
        corners = self.vertices[self.triangles]
        normals = numpy.cross(
            corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        )
        areas = numpy.linalg.norm(normals, axis=1)
        is_face = areas > 0
        normals[is_face] /= areas[is_face, None]
        owners = self.vertex_owners[self.triangles[:, 0]]
        result = numpy.empty(len(self.geom_ids))
        for index, pose in enumerate(poses):
            faces = (owners == index) & is_face
            geom_P_points = (points - pose[9:]) @ pose[:9].reshape(3, 3)
            heights = geom_P_points @ normals[faces].T - (
                normals[faces] * corners[faces, 0]
            ).sum(axis=1)
            result[index] = heights.max(axis=1).min()
        return result

    @staticmethod
    def geoms_near(
        *,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        positions: NDArray[numpy.float64],
        clearance: float,
    ) -> NDArray[numpy.int64]:
        """
        :param model: The model of the scene.
        :param data: The state the scene is in.
        :param positions: The vertices of the cloth.
        :param clearance: How far from the cloth a geom counts as near, in metres.
        :return: The ids of the colliding geoms whose bounding box reaches the box around
            the cloth, and those of every colliding plane.
        """
        rotations = data.geom_xmat.reshape(-1, 3, 3)
        centres = data.geom_xpos + numpy.einsum(
            "gij,gj->gi", rotations, model.geom_aabb[:, :3]
        )
        extents = numpy.einsum(
            "gij,gj->gi", numpy.abs(rotations), model.geom_aabb[:, 3:]
        )
        near = (
            (centres + extents >= positions.min(axis=0) - clearance)
            & (centres - extents <= positions.max(axis=0) + clearance)
        ).all(axis=1)
        near |= model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
        near &= (model.geom_contype | model.geom_conaffinity) != 0
        return numpy.flatnonzero(near)

    @staticmethod
    def _surface_of(*, model: mujoco.MjModel, geom_id: int) -> trimesh.Trimesh:
        """
        :param model: The model holding the geom.
        :param geom_id: The id of the geom.
        :return: The surface of the geom in its own frame; that of a mesh is its convex
            hull, which is what MuJoCo collides it as.
        :raises ColliderWithoutSurfaceError: If the geom's type has no such surface.
        """
        size = model.geom_size[geom_id]
        match mujoco.mjtGeom(model.geom_type[geom_id]):
            case mujoco.mjtGeom.mjGEOM_BOX:
                return trimesh.creation.box(extents=2 * size)
            case mujoco.mjtGeom.mjGEOM_SPHERE:
                return trimesh.creation.icosphere(radius=size[0])
            case mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                return trimesh.creation.icosphere().apply_scale(size)
            case mujoco.mjtGeom.mjGEOM_CAPSULE:
                capsule = trimesh.creation.capsule(height=2 * size[1], radius=size[0])
                return capsule.apply_translation(-capsule.bounds.mean(axis=0))
            case mujoco.mjtGeom.mjGEOM_CYLINDER:
                return trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
            case mujoco.mjtGeom.mjGEOM_PLANE:
                return SceneColliders._slab_below_plane(half_extents=size[:2])
            case mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.mesh(model.geom_dataid[geom_id])
                first_vertex = mesh.vertadr[0]
                return trimesh.convex.convex_hull(
                    model.mesh_vert[first_vertex : first_vertex + mesh.vertnum[0]]
                )
            case unsupported:
                raise ColliderWithoutSurfaceError(
                    geom_id=int(geom_id), geom_type=unsupported.name
                )

    @staticmethod
    def _slab_below_plane(
        *,
        half_extents: NDArray[numpy.float64],
        endless_half_extent: float = 50.0,
        thickness: float = 1.0,
    ) -> trimesh.Trimesh:
        """
        :param half_extents: The plane's half extents, zero where it is endless.
        :param endless_half_extent: The half extent an endless plane gets, in metres.
        :param thickness: How far the slab reaches down, in metres.
        :return: A slab whose top is the plane.
        """
        reach = numpy.where(half_extents > 0, half_extents, endless_half_extent)
        slab = trimesh.creation.box(extents=[*(2 * reach), thickness])
        return slab.apply_translation([0, 0, -thickness / 2])


# %% friction that differs between colliders


@warp.kernel
def add_friction_of_colliders(
    positions: warp.array[warp.vec3],
    previous_positions: warp.array[warp.vec3],
    contact_points: warp.array2d[warp.vec3],
    contact_motions: warp.array2d[warp.vec3],
    contact_normals: warp.array2d[warp.vec3],
    contact_distance: float,
    contact_stiffness: float,
    friction_differences: warp.array[float],
    smoothing_distance: float,
    gradient: warp.array[warp.vec3],
) -> None:
    """
    Add what friction with some colliders exceeds the friction NeDO reckons with by.

    :param positions: Where the vertices are.
    :param previous_positions: Where they were at the last step.
    :param contact_points: The point of each collider closest to each vertex.
    :param contact_motions: How far each of these points moved in this step.
    :param contact_normals: The direction each collider pushes each vertex to.
    :param contact_distance: From which distance on a collider pushes.
    :param contact_stiffness: How strongly it does.
    :param friction_differences: By how much each collider's friction coefficient
        exceeds NeDO's.
    :param smoothing_distance: Below which sliding distance friction fades out.
    :param gradient: The energy's gradient, which the friction is added to.
    """
    vertex, collider = warp.tid()
    normal = contact_normals[vertex, collider]
    gap = warp.dot(positions[vertex] - contact_points[vertex, collider], normal)
    _, load = contact_potential(gap, contact_distance, contact_stiffness)
    if load <= 0.0:
        return
    sliding = (
        positions[vertex]
        - previous_positions[vertex]
        - contact_motions[vertex, collider]
    )
    _, slip_gradient = friction_work(
        sliding, normal, friction_differences[collider] * load, smoothing_distance
    )
    warp.atomic_add(gradient, vertex, slip_gradient)


@dataclass(eq=False, kw_only=True)
class EnergyWithFrictionOfColliders(Energy):
    """
    The energy NeDO minimizes, with a friction coefficient of its own for each collider.
    """

    cloth_model: Model
    """
    NeDO's description of the cloths.
    """

    solver_configuration: SolverConfig
    """
    How NeDO solves a step.
    """

    friction_differences: torch.Tensor
    """
    By how much the friction coefficient of each collider exceeds that of
    :attr:`cloth_model`, on the GPU.
    """

    def __post_init__(self) -> None:
        """
        Get NeDO's own part of the energy ready.
        """
        super().__init__(self.cloth_model, self.solver_configuration)

    @called_positionally
    def gradient(
        self,
        candidate: torch.Tensor,
        inertial: torch.Tensor,
        current: torch.Tensor,
        body_contact: ContactPlanes | None = None,
        **options: Any,
    ) -> torch.Tensor:
        """
        Differs from NeDO's in what friction with the colliders adds.
        """
        gradient = super().gradient(
            candidate, inertial, current, body_contact, **options
        )
        if body_contact is None:
            return gradient
        configuration = self.model.config
        # on the stream of NeDO's own kernels, which write the gradient first
        with warp.ScopedStream(
            warp_stream(candidate.device), sync_enter=False, sync_exit=False
        ):
            self.launcher.launch(
                add_friction_of_colliders,
                (len(candidate), len(self.friction_differences)),
                inputs=[
                    (candidate, warp.vec3),
                    (current, warp.vec3),
                    (body_contact.collision_points, warp.vec3),
                    (body_contact.collision_displacement, warp.vec3),
                    (body_contact.collision_normals, warp.vec3),
                    configuration.body_contact_radius,
                    configuration.body_contact_stiffness,
                    self.friction_differences,
                    configuration.friction_eps * configuration.dt,
                    (gradient, warp.vec3),
                ],
            )
        return gradient


# %% a first guess that expects friction


@warp.kernel(module="unique", enable_backward=False)
def add_contacts_between_patches(
    positions: warp.array[warp.vec3],
    velocities: warp.array[warp.vec3],
    faces: warp.array2d[warp.int32],
    edges: warp.array2d[warp.int32],
    vertex_of_pair: warp.array[warp.int32],
    face_of_pair: warp.array[warp.int32],
    first_edge_of_pair: warp.array[warp.int32],
    second_edge_of_pair: warp.array[warp.int32],
    bucket_ends: warp.array[warp.int32],
    patch_of_vertex: warp.array[warp.int32],
    contact_distance: float,
    contact_stiffness: float,
    edge_epsilon: float,
    loads: warp.array2d[float],
    tangents: warp.array2d[warp.mat33],
    slips: warp.array2d[warp.vec3],
) -> None:
    """
    Sum up how the patches of cloth touch each other.

    :param positions: Where the vertices are.
    :param velocities: How fast they move.
    :param faces: The vertices of each triangle.
    :param edges: The vertices of each edge.
    :param vertex_of_pair: The vertex of each close vertex and triangle.
    :param face_of_pair: The triangle of each of these.
    :param first_edge_of_pair: The first of each two close edges.
    :param second_edge_of_pair: The second of these.
    :param bucket_ends: How many of the pairs count, last of each half for all.
    :param patch_of_vertex: The patch each vertex belongs to.
    :param contact_distance: From which distance on layers push each other.
    :param contact_stiffness: How strongly they do.
    :param edge_epsilon: Below which length NeDO takes an edge for a point.
    :param loads: How hard the patches press on each other.
    :param tangents: The projection onto the surface they touch in, times the load.
    :param slips: How fast the first patch slides over the second, times the load.
    """
    pair = warp.tid()
    face_pair_count = vertex_of_pair.shape[0]
    if pair < face_pair_count and pair >= bucket_ends[15]:
        return
    if pair - face_pair_count >= bucket_ends[31]:
        return
    is_active, corners, weights, _, force = _cross_contact_pair(
        pair,
        face_pair_count,
        positions,
        positions,
        faces,
        edges,
        vertex_of_pair,
        face_of_pair,
        first_edge_of_pair,
        second_edge_of_pair,
        contact_distance,
        contact_stiffness,
        0.0,
        1.0,
        edge_epsilon,
    )
    if not is_active:
        return
    first = patch_of_vertex[corners[0]]
    second = patch_of_vertex[corners[2]]
    load = warp.length(force)
    if first == second or load <= 0.0:
        return
    velocity = warp.vec3(0.0)
    for corner in range(4):
        velocity += weights[corner] * velocities[corners[corner]]
    normal = force / load
    tangent = load * (warp.identity(n=3, dtype=float) - warp.outer(normal, normal))
    slip = tangent @ velocity
    warp.atomic_add(loads, first, second, load)
    warp.atomic_add(loads, second, first, load)
    warp.atomic_add(tangents, first, second, tangent)
    warp.atomic_add(tangents, second, first, tangent)
    warp.atomic_add(slips, first, second, slip)
    warp.atomic_add(slips, second, first, -slip)


@warp.kernel(module="unique", enable_backward=False)
def add_contacts_with_colliders(
    positions: warp.array[warp.vec3],
    velocities: warp.array[warp.vec3],
    contact_points: warp.array2d[warp.vec3],
    contact_motions: warp.array2d[warp.vec3],
    contact_normals: warp.array2d[warp.vec3],
    patch_of_vertex: warp.array[warp.int32],
    patch_count: int,
    duration: float,
    contact_distance: float,
    contact_stiffness: float,
    loads: warp.array2d[float],
    tangents: warp.array2d[warp.mat33],
    slips: warp.array2d[warp.vec3],
) -> None:
    """
    Sum up how the patches of cloth touch the colliders, listed after the patches.

    :param positions: Where the vertices are.
    :param velocities: How fast they move.
    :param contact_points: The point of each collider closest to each vertex.
    :param contact_motions: How far each of these points moves in this step.
    :param contact_normals: The direction each collider pushes each vertex to.
    :param patch_of_vertex: The patch each vertex belongs to.
    :param patch_count: How many patches there are.
    :param duration: How long a step is, in seconds.
    :param contact_distance: From which distance on a collider pushes.
    :param contact_stiffness: How strongly it does.
    :param loads: How hard the patches press on each collider.
    :param tangents: The projection onto the surface they touch in, times the load.
    :param slips: How fast each patch slides over the collider, times the load.
    """
    vertex, collider = warp.tid()
    normal = contact_normals[vertex, collider]
    gap = warp.dot(positions[vertex] - contact_points[vertex, collider], normal)
    _, load = contact_potential(gap, contact_distance, contact_stiffness)
    if load <= 0.0:
        return
    velocity = velocities[vertex] - contact_motions[vertex, collider] / duration
    tangent = load * (warp.identity(n=3, dtype=float) - warp.outer(normal, normal))
    patch = patch_of_vertex[vertex]
    warp.atomic_add(loads, patch, patch_count + collider, load)
    warp.atomic_add(tangents, patch, patch_count + collider, tangent)
    warp.atomic_add(slips, patch, patch_count + collider, tangent @ velocity)


@dataclass(eq=False, kw_only=True)
class ClothPatches:
    """
    The cloth cut into patches of about the same size, each moving as a whole.
    """

    patch_of_vertex: torch.Tensor
    """
    The patch each vertex belongs to.
    """

    masses: torch.Tensor
    """
    The mass of each patch, in kilograms.
    """

    blending: torch.Tensor
    """
    How much each vertex follows each patch near it, as a sparse matrix.
    """

    @classmethod
    def from_model(cls, *, model: Model, wanted_count: int) -> ClothPatches:
        """
        :param model: NeDO's description of the cloths.
        :param wanted_count: About how many patches to cut them into.
        :return: The patches, none of which reaches from one layer to another.
        """
        rest = model.rest.double().cpu().numpy()
        edges = model.edges.cpu().numpy()
        vertex_count = len(rest)
        lengths = numpy.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
        neighbours = csr_matrix((lengths, edges.T), shape=(vertex_count, vertex_count))
        area = trimesh.Trimesh(rest, model.faces.cpu().numpy(), process=False).area
        radius = math.sqrt(area / wanted_count)
        nearest = numpy.full(vertex_count, numpy.inf)
        patch_of_vertex = numpy.zeros(vertex_count, dtype=numpy.int64)
        followers, weights = [], []
        while (remaining := numpy.flatnonzero(nearest > radius)).size:
            distances = dijkstra(
                neighbours, directed=False, indices=remaining[0], limit=2 * radius
            )
            is_nearer = distances < nearest
            patch_of_vertex[is_nearer] = len(followers)
            nearest = numpy.minimum(nearest, distances)
            followers.append(numpy.flatnonzero(distances < 2 * radius))
            weights.append(1 - distances[followers[-1]] / (2 * radius))
        patch_count = len(followers)
        patches = numpy.repeat(
            numpy.arange(patch_count), [len(vertices) for vertices in followers]
        )
        blending = csr_matrix(
            (numpy.concatenate(weights), (numpy.concatenate(followers), patches)),
            shape=(vertex_count, patch_count),
        )
        blending = csr_matrix(blending.multiply(1 / blending.sum(axis=1)))
        device = model.rest.device
        patch_of_vertex = torch.as_tensor(patch_of_vertex, device=device)
        return cls(
            patch_of_vertex=patch_of_vertex.int(),
            masses=model.vertex_mass.new_zeros(patch_count).index_add(
                0, patch_of_vertex, model.vertex_mass
            ),
            blending=torch.sparse_csr_tensor(
                torch.as_tensor(blending.indptr),
                torch.as_tensor(blending.indices),
                torch.as_tensor(blending.data, dtype=model.rest.dtype),
                size=blending.shape,
                device=device,
            ),
        )


@dataclass(eq=False, kw_only=True)
class SlidingPatches:
    """
    How patches of cloth press on and slide over each other and the colliders.

    Each row stands for a patch, each column for a patch or, after these, a collider.
    """

    masses: torch.Tensor
    """
    The mass of each patch, in kilograms.
    """

    greatest_frictions: torch.Tensor
    """
    How strongly friction can hold each of the two, in newtons.
    """

    tangents: torch.Tensor
    """
    The projection onto the surface the two touch in.
    """

    slips: torch.Tensor
    """
    How fast the first slides over the second, in metres per second.
    """

    def compute_velocity_changes(
        self,
        *,
        duration: float,
        fading_speed: float,
        round_count: int = 5,
        solver_iteration_count: int = 12,
    ) -> torch.Tensor:
        """
        :param duration: For how long friction acts, in seconds.
        :param fading_speed: Below which sliding speed friction fades out.
        :param round_count: How often friction is adapted to the sliding left over.
        :param solver_iteration_count: How many steps each round takes to balance all
            patches.
        :return: By how much friction changes the velocity of each patch.
        """
        patch_count = len(self.masses)
        changes = self.slips.new_zeros(patch_count, 3)
        inertia = torch.diag_embed(self.masses[:, None].expand(-1, 3))
        for _ in range(round_count):
            of_others = self.slips.new_zeros(self.slips.shape[1], 3)
            of_others[:patch_count] = changes
            relative = (changes[:, None] - of_others)[..., None]
            sliding = self.slips + (self.tangents @ relative)[..., 0]
            speeds = sliding.norm(dim=-1).clamp_min(fading_speed)
            holds = self.greatest_frictions * duration / speeds
            blocks = -holds[..., None, None] * self.tangents
            matrix = blocks[:, :patch_count].contiguous()
            matrix.diagonal(dim1=0, dim2=1).add_(
                (inertia - blocks.sum(dim=1)).permute(1, 2, 0)
            )
            matrix = matrix.permute(0, 2, 1, 3).reshape(3 * patch_count, -1)
            impulses = -(holds[..., None] * self.slips).sum(dim=1).flatten()
            changes = self._balance(
                matrix=matrix,
                impulses=impulses,
                start=changes.flatten(),
                iteration_count=solver_iteration_count,
            ).reshape(-1, 3)
        return changes

    @staticmethod
    def _balance(
        *,
        matrix: torch.Tensor,
        impulses: torch.Tensor,
        start: torch.Tensor,
        iteration_count: int,
    ) -> torch.Tensor:
        """
        Solve a system of linear equations by conjugate gradients.

        :param matrix: The symmetric, positive definite matrix of the system.
        :param impulses: Its right-hand side.
        :param start: A first guess of the solution.
        :param iteration_count: How many steps to take.
        :return: The solution.
        """
        tiny = torch.finfo(matrix.dtype).tiny
        scaling = 1 / matrix.diagonal()
        solution = start
        residual = impulses - matrix @ solution
        direction = scaled = scaling * residual
        progress = residual @ scaled
        for _ in range(iteration_count):
            product = matrix @ direction
            length = progress / (direction @ product).clamp_min(tiny)
            solution = solution + length * direction
            residual = residual - length * product
            scaled = scaling * residual
            previous_progress, progress = progress, residual @ scaled
            direction = (
                scaled + progress / previous_progress.clamp_min(tiny) * direction
            )
        return solution


@dataclass(eq=False, kw_only=True)
class SolverExpectingFriction(Solver):
    """
    Starts every step from cloth that friction has already sped up or braked.

    NeDO's iterations move single vertices well but hardly whole layers, so layers of
    finely meshed cloth would slide over each other and the table almost freely.

    .. note:: NeDO's compiled steps start without this.
    """

    model: Model
    """
    NeDO's description of the cloths.
    """

    network: LearnedOptimizer
    """
    The trained solver.
    """

    body_query: BodyContactQuery | None
    """
    NeDO's search for contacts with the colliders, ``None`` without any.
    """

    pin_indices: torch.Tensor
    """
    The indices of the vertices held.
    """

    config: SolverConfig
    """
    How a step is solved.
    """

    friction_coefficients: torch.Tensor
    """
    The friction coefficient between cloth and each connected surface of the colliders,
    on the GPU.
    """

    patch_count: int = 300
    """
    About how many patches of cloth friction is balanced between.
    """

    _patches: ClothPatches = field(init=False, repr=False)
    """
    These patches.
    """

    def __post_init__(self) -> None:
        """
        Get NeDO's own part and the patches ready.
        """
        super().__init__(
            self.model,
            self.network,
            torch.empty((0, 3), dtype=torch.long, device=self.model.rest.device),
            config=self.config,
            body_query=self.body_query,
            pin_indices=self.pin_indices,
        )
        self._patches = ClothPatches.from_model(
            model=self.model, wanted_count=self.patch_count
        )

    @called_positionally
    def predict(
        self, state: State, control: Control, **options: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Differs from NeDO's in the friction the guess expects.
        """
        inertial, target = super().predict(state, control, **options)
        if state.collision_snapshot is None:
            return inertial, target
        configuration = self.model.config
        changes = self._find_sliding_patches(
            state=state, velocities=(inertial - state.positions) / configuration.dt
        ).compute_velocity_changes(
            duration=configuration.dt, fading_speed=configuration.friction_eps
        )
        changes = self._patches.blending @ changes
        changes[self.pin_indices] = 0
        return inertial, target + changes * configuration.dt

    def _find_sliding_patches(
        self, *, state: State, velocities: torch.Tensor
    ) -> SlidingPatches:
        """
        :param state: The cloth at the start of the step.
        :param velocities: How fast the vertices would move without friction.
        :return: How its patches slide then.
        """
        configuration = self.model.config
        patch_count = len(self._patches.masses)
        collider_count = len(self.friction_coefficients)
        shape = (patch_count, patch_count + collider_count)
        loads = velocities.new_zeros(shape)
        tangents = velocities.new_zeros(*shape, 3, 3)
        slips = velocities.new_zeros(*shape, 3)
        sums = [loads, (tangents, warp.mat33), (slips, warp.vec3)]
        cloth = [(state.positions, warp.vec3), (velocities, warp.vec3)]
        pairs = state.collision_snapshot.contacts
        pair_count = len(pairs.vertex_ids) + len(pairs.edge_a)
        with warp.ScopedStream(
            warp_stream(velocities.device), sync_enter=False, sync_exit=False
        ):
            if pair_count:
                self._launcher.launch(
                    add_contacts_between_patches,
                    pair_count,
                    [
                        *cloth,
                        self.model.faces.int(),
                        self.model.edges.int(),
                        *pairs.tensors(),
                        pairs.bucket_ends,
                        self._patches.patch_of_vertex,
                        configuration.cloth_contact_radius,
                        configuration.cloth_contact_stiffness,
                        self.config.edge_eps,
                        *sums,
                    ],
                )
            if state.body_contact is not None:
                contact = state.body_contact
                self._launcher.launch(
                    add_contacts_with_colliders,
                    (len(velocities), collider_count),
                    [
                        *cloth,
                        (contact.collision_points, warp.vec3),
                        (contact.collision_displacement, warp.vec3),
                        (contact.collision_normals, warp.vec3),
                        self._patches.patch_of_vertex,
                        patch_count,
                        configuration.dt,
                        configuration.body_contact_radius,
                        configuration.body_contact_stiffness,
                        *sums,
                    ],
                )
        coefficients = torch.cat(
            [
                loads.new_full((patch_count,), self.model.material.cloth_friction),
                self.friction_coefficients,
            ]
        )
        divisors = loads.clamp_min(torch.finfo(loads.dtype).tiny)
        return SlidingPatches(
            masses=self._patches.masses,
            greatest_frictions=coefficients * loads,
            tangents=tangents / divisors[..., None, None],
            slips=slips / divisors[..., None],
        )


# %% the engine


@dataclass(eq=False, kw_only=True)
class NedoClothEngine(ClothEngine):
    """
    Simulates cloth with NeDO on an NVIDIA GPU.

    Layers never pass through each other, and several cloths lie on top of each other as one.

    .. warning:: NeDO's authors ask to use its trained weights for research only.

    .. note:: The cloth pulls on the body holding it, but pushes back on what it merely
        touches only with :attr:`pushes_bodies`. The fingers holding cloth pass through
        it until they are clear of it again.
    """

    checkpoint_path: Path
    """
    The trained weights, a file of the ``checkpoints`` folder of NeDO's repository.
    """

    step_size: float = 1 / 300
    """
    How much time one step of the cloth takes, in seconds.
    """

    iterations: int = 30
    """
    How often NeDO improves its solution of a step.

    A cloth of 2,000 vertices lies still with 10, one of 50,000 needs 20 or more.
    """

    shear_stiffness: float = 25.0
    """
    How strongly the cloth resists being sheared, in newtons per metre.

    Together with :attr:`area_stiffness` it sets the :attr:`tensile_stiffness`.

    .. note:: Stiffer cloth needs shorter steps: 1/600 s suits 100 N/m and 1/1800 s the
        1000 N/m of woven cotton.
    """

    area_stiffness: float = 40.0
    """
    How strongly the cloth resists a change of its area, in newtons per metre: Lamé's
    first parameter.
    """

    friction: float = 0.5
    """
    The friction coefficient between cloth and anything it touches, cloth included,
    unless :attr:`friction_of_bodies` names it.
    """

    friction_of_bodies: dict[str, float] = field(default_factory=dict)
    """
    The friction coefficient between cloth and the bodies of these names.
    """

    friction_fading_speed: float = 1e-3
    """
    Below which sliding speed friction fades out, in metres per second.

    Cloth that friction can hold creeps instead of holding still, always slower than
    this.
    """

    velocity_diffusivity: float = 5e-4
    """
    How fast neighbouring parts of the cloth take on each other's velocity, in square
    metres per second, as its yarns rub against each other.

    Without it cloth springs back and trembles like rubber.
    """

    contact_distance: float = 2e-3
    """
    From which distance on touching surfaces push each other away, in metres.
    """

    contact_stiffness: float = 1000.0
    """
    How strongly they do, in newtons per metre.
    """

    contact_search_distance: float = 0.01
    """
    How far apart parts of the cloth may be to be checked for contact, in metres.

    The cloth moves by less than this in one iteration.
    """

    compiles_device_graph: bool = False
    """
    Whether NeDO compiles its steps into one device graph, which is faster but requires
    a driver of CUDA 12.4 or newer.
    """

    resting_time: float = 0.5
    """
    Over how much time, in seconds, the cloth is checked for being at rest.
    """

    resting_distance: float = 1e-3
    """
    How far cloth at rest may drift in that time, in metres.

    Cloth at rest is left as it lies.
    """

    waking_distance: float = 0.05
    """
    How close to resting cloth something has to move, in metres, to have it simulated
    again.
    """

    collider_distance: float = 0.3
    """
    How close to the cloth a geom has to be, in metres, to be handed to NeDO, which
    slows down with every geom.
    """

    computing_time: float = field(init=False, default=0.0)
    """
    How much real time simulating the cloth has taken, in seconds.
    """

    pushes_bodies: bool = False
    """
    Whether the cloth pushes back on what it touches, so that fingers closing with a
    limited force hold it by friction.

    .. warning:: The push lasts for a whole :attr:`step_size`, which makes light bodies
        tremble whose joints have little damping.
    """

    _network: LearnedOptimizer = field(init=False, repr=False)
    """
    The trained solver.
    """

    _last_displacements: torch.Tensor = field(init=False, repr=False)
    """
    How far each vertex moved in the last step.
    """

    _geom_poses_one_step_ago: NDArray[numpy.float64] = field(init=False, repr=False)
    """
    Where every geom was before the last step, see :meth:`_poses_of_every_geom`.
    """

    _origin: NDArray[numpy.float64] = field(init=False, repr=False)
    """
    The point of the world NeDO computes around, close to the cloth, since it computes
    in single precision.
    """

    _colliders: SceneColliders = field(init=False, repr=False)
    """
    The surfaces that push the cloth.
    """

    _holding_geom_ids: NDArray[numpy.int64] = field(init=False, repr=False)
    """
    The geoms that hold cloth, or have let go of it and still touch it, which do not
    push it.
    """

    _geom_poses: NDArray[numpy.float64] = field(init=False, repr=False)
    """
    Where every geom of the scene was after the last step.
    """

    _collider_vertices: torch.Tensor = field(init=False, repr=False)
    """
    The colliders' vertices in their own frames, on the GPU.
    """

    _collider_vertex_owners: torch.Tensor = field(init=False, repr=False)
    """
    Which collider each of them belongs to, on the GPU.
    """

    _collider_query: BodyContactQuery | None = field(init=False, repr=False)
    """
    NeDO's search for contacts with the colliders, ``None`` without any.
    """

    _model: Model = field(init=False, repr=False)
    """
    NeDO's description of the cloths, held by nothing.
    """

    _neighbours: torch.Tensor = field(init=False, repr=False)
    """
    The two vertices of every edge of the cloths, on the GPU.
    """

    _mean_edge_length: float = field(init=False, repr=False)
    """
    How long these edges are on average, in metres.
    """

    _solver: SolverExpectingFriction = field(init=False, repr=False)
    """
    NeDO's solver of the cloths as they are held now.
    """

    _state: State = field(init=False, repr=False)
    """
    The cloths' state on the GPU.
    """

    _is_at_rest: bool = field(init=False, default=False, repr=False)
    """
    Whether the cloth is left as it lies.
    """

    _observed_positions: NDArray[numpy.float64] = field(init=False, repr=False)
    """
    Where the cloth was when it was last checked for being at rest.
    """

    _observed_step_count: int = field(init=False, default=0, repr=False)
    """
    How many steps it has been simulated since.
    """

    def __post_init__(self) -> None:
        """
        Read the trained solver from :attr:`checkpoint_path`.
        """
        weights = inference_weights(load_checkpoint(self.checkpoint_path))
        network = LearnedOptimizer(**weights["config"]["network"])
        network.load_state_dict(weights["network"])
        self._network = network.to(self.device).eval()

    @property
    def device(self) -> torch.device:
        """
        The GPU everything is computed on.
        """
        return torch.device("cuda")

    @property
    def tensile_stiffness(self) -> float:
        """
        How strongly the cloth resists being pulled in one direction while it is free to
        become narrower, in newtons per metre.
        """
        return (
            4
            * self.shear_stiffness
            * (self.shear_stiffness + self.area_stiffness)
            / (2 * self.shear_stiffness + self.area_stiffness)
        )

    @property
    def nedo_R_world(self) -> NDArray[numpy.float64]:
        """
        The rotation from the world, whose z-axis points up, into NeDO's frame, whose
        y-axis does.
        """
        return numpy.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

    # %% getting ready

    def _prepare(self, *, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._separate_layers()
        self._origin = self.positions.mean(axis=0)
        self._geom_poses = self._poses_of_every_geom(data=data)
        self._geom_poses_one_step_ago = self._geom_poses
        self._holding_geom_ids = numpy.empty(0, dtype=numpy.int64)
        self._model = self._describe_cloths()
        surface = trimesh.Trimesh(self.positions, self._triangles, process=False)
        self._neighbours = torch.tensor(surface.edges_unique, device=self.device)
        self._mean_edge_length = float(surface.edges_unique_length.mean())
        self._state = State(
            self._to_nedo_points(points=self.positions),
            self._to_tensor(values=self.velocities @ self.nedo_R_world.T),
        )
        self._last_displacements = self._state.velocity * self.step_size
        self._choose_colliders(model=model, data=data, distance=self.collider_distance)

    def _choose_colliders(
        self, *, model: mujoco.MjModel, data: mujoco.MjData, distance: float
    ) -> None:
        """
        Hand the geoms near the cloth to NeDO.

        :param model: The model of the scene.
        :param data: The state the scene is in.
        :param distance: How close to the cloth they have to be, in metres.
        """
        near = SceneColliders.geoms_near(
            model=model, data=data, positions=self.positions, clearance=distance
        )
        self._colliders = SceneColliders.from_geoms(
            model=model, geom_ids=numpy.setdiff1d(near, self._holding_geom_ids)
        )
        self._collider_vertices = self._to_tensor(values=self._colliders.vertices)
        self._collider_vertex_owners = torch.as_tensor(
            self._colliders.vertex_owners, device=self.device
        )
        self._collider_query = (
            BodyContactQuery(
                torch.as_tensor(self._colliders.triangles, device=self.device)
            )
            if len(self._colliders.triangles)
            else None
        )
        self._apply_grips()

    @staticmethod
    def _poses_of_every_geom(*, data: mujoco.MjData) -> NDArray[numpy.float64]:
        """
        :param data: The state the scene is in.
        :return: Of each geom the rotation, row by row, followed by the position.
        """
        return numpy.hstack([data.geom_xmat, data.geom_xpos])

    def _describe_cloths(self) -> Model:
        """
        :return: NeDO's description of the cloths, held by nothing.
        """
        rest = numpy.concatenate([cloth.vertices for cloth in self.cloths])
        model = ModelBuilder(
            self._to_nedo_points(points=rest),
            torch.as_tensor(self._triangles, dtype=torch.long, device=self.device),
        ).build(
            Material(
                density=1.0,
                tri_ke=self.shear_stiffness,
                tri_ka=self.area_stiffness,
                edge_ke=1.0,
                friction=self.friction,
                cloth_friction=self.friction,
            ),
            PhysicsConfig(
                dt=self.step_size,
                body_contact_radius=self.contact_distance,
                cloth_contact_radius=self.contact_distance,
                body_contact_stiffness=self.contact_stiffness,
                cloth_contact_stiffness=self.contact_stiffness,
                friction_eps=self.friction_fading_speed,
            ),
        )
        return self._apply_material_of_each_cloth(model=model)

    def _apply_material_of_each_cloth(self, *, model: Model) -> Model:
        """
        :param model: A description of the cloths with unit density and bending
            stiffness.
        :return: The same description with the density and the bending rigidity of each
            :class:`ClothMesh`.

        .. note:: NeDO's own stiffness of an edge would let the same cloth bend more
            easily the finer its mesh is. Relating it to the areas beside the edge makes
            a sheet take half its rigidity times its squared curvature per area.
        """
        density = torch.empty_like(model.vertex_mass)
        rigidity = torch.empty_like(model.vertex_mass)
        for cloth in self.cloths:
            vertices = self.vertices_of(cloth_name=cloth.name)
            density[vertices] = cloth.areal_density
            rigidity[vertices] = cloth.bending_rigidity
        # a hinge lists the two vertices opposite of its edge, then those of the edge
        hinges = model.rest[model.bending_indices]
        edges = hinges[:, 3] - hinges[:, 2]
        areas = sum(
            torch.linalg.cross(edges, hinges[:, side] - hinges[:, 2]).norm(dim=-1) / 2
            for side in range(2)
        )
        return replace(
            model,
            vertex_mass=model.vertex_mass * density,
            bending_weight=rigidity[model.bending_indices[:, 2]]
            * edges.square().sum(dim=-1)
            / areas,
        )

    @property
    def _triangles(self) -> NDArray[numpy.int64]:
        """
        The indices of the vertices of every cloth's triangles.
        """
        return numpy.concatenate(
            [
                cloth.triangles + self.vertices_of(cloth_name=cloth.name).start
                for cloth in self.cloths
            ]
        )

    def _separate_layers(self, *, round_count: int = 100) -> None:
        """
        Move vertices of :attr:`positions` towards their neighbours where the cloths
        pass through themselves or each other, until they no longer do. NeDO would keep
        such layers apart on the wrong side and tear the cloth.

        :param round_count: How often to try.
        :raises ClothPassesThroughItselfError: If they still do after that.
        """
        surface = trimesh.Trimesh(self.positions, self._triangles, process=False)
        for _ in range(round_count):
            crossing_vertices = self._find_crossing_vertices(surface=surface)
            if len(crossing_vertices) == 0:
                self.positions = numpy.array(surface.vertices)
                return
            surface.vertices[crossing_vertices] = [
                (
                    surface.vertices[vertex]
                    + surface.vertices[surface.vertex_neighbors[vertex]].mean(axis=0)
                )
                / 2
                for vertex in crossing_vertices
            ]
        raise ClothPassesThroughItselfError(
            cloth_names=[cloth.name for cloth in self.cloths],
            crossing_vertex_count=len(crossing_vertices),
        )

    @staticmethod
    def _find_crossing_vertices(*, surface: trimesh.Trimesh) -> NDArray[numpy.int64]:
        """
        :param surface: The surface of the cloths.
        :return: The indices of the vertices of every edge that passes through a triangle
            it shares no vertex with, and of those triangles.
        """
        positions, triangles = numpy.asarray(surface.vertices), surface.faces
        edges = surface.edges_unique
        starts, ends = positions[edges[:, 0]], positions[edges[:, 1]]
        corners = positions[triangles]
        centroids = corners.mean(axis=1)
        reach = (
            numpy.linalg.norm(corners - centroids[:, None], axis=2).max()
            + numpy.linalg.norm(ends - starts, axis=1).max() / 2
        )
        neighbours = cKDTree((starts + ends) / 2).sparse_distance_matrix(
            cKDTree(centroids), reach, output_type="ndarray"
        )
        edge, triangle = neighbours["i"], neighbours["j"]
        apart = (triangles[triangle][:, :, None] != edges[edge][:, None, :]).all(
            axis=(1, 2)
        )
        edge, triangle = edge[apart], triangle[apart]
        # Möller-Trumbore: where along the edge, and where in the triangle, they meet
        direction = ends[edge] - starts[edge]
        first_side = corners[triangle, 1] - corners[triangle, 0]
        second_side = corners[triangle, 2] - corners[triangle, 0]
        normal = numpy.cross(direction, second_side)
        determinant = (first_side * normal).sum(axis=1)
        # an edge within the plane of the triangle passes along it, not through it
        lengths = numpy.linalg.norm([direction, first_side, second_side], axis=2)
        is_crossing = numpy.abs(determinant) > 1e-9 * lengths.prod(axis=0)
        determinant = numpy.where(is_crossing, determinant, 1.0)
        offset = starts[edge] - corners[triangle, 0]
        cross = numpy.cross(offset, first_side)
        first_weight = (offset * normal).sum(axis=1) / determinant
        second_weight = (direction * cross).sum(axis=1) / determinant
        along = (second_side * cross).sum(axis=1) / determinant
        is_crossing &= (first_weight >= 0) & (second_weight >= 0)
        is_crossing &= (first_weight + second_weight <= 1) & (along >= 0) & (along <= 1)
        return numpy.unique(
            numpy.concatenate(
                [
                    edges[edge[is_crossing]].ravel(),
                    triangles[triangle[is_crossing]].ravel(),
                ]
            )
        )

    def _friction_differences(self) -> torch.Tensor:
        """
        :return: By how much the friction coefficient of each connected surface of the
            colliders exceeds :attr:`friction`, on the GPU.
        """
        if self._collider_query is None:
            return torch.empty(0, device=self.device)
        model = self._prepared_model
        frictions = {
            model.body(name).id: friction
            for name, friction in self.friction_of_bodies.items()
        }
        differences = [
            frictions.get(int(model.geom_bodyid[geom_id]), self.friction)
            - self.friction
            for geom_id in self._colliders.geom_ids
        ]
        return self._to_tensor(values=numpy.array(differences)[self._surface_owners])

    @property
    def _surface_owners(self) -> NDArray[numpy.int64]:
        """
        For each connected surface NeDO found, which of the colliders' geoms it belongs
        to.
        """
        first_vertices = [
            int(vertices[0]) for vertices in self._collider_query.component_indices
        ]
        return self._colliders.vertex_owners[first_vertices]

    def _apply_grips(self) -> None:
        held = torch.zeros(len(self.positions), dtype=torch.bool, device=self.device)
        held[torch.as_tensor(self._held_vertices, device=self.device)] = True
        self._solver = SolverExpectingFriction(
            model=replace(self._model, pinned=held),
            network=self._network,
            friction_coefficients=self.friction + self._friction_differences(),
            body_query=self._collider_query,
            pin_indices=torch.as_tensor(self._held_vertices, device=self.device),
            config=SolverConfig(
                iterations=self.iterations,
                dat=True,
                query_radius=self.contact_search_distance,
                reuse_contacts=True,
                collision_backend="counting",
                cuda_graph=self.compiles_device_graph,
            ),
        )
        if self.friction_of_bodies and self._collider_query is not None:
            self._solver.energy = EnergyWithFrictionOfColliders(
                cloth_model=self._solver.model,
                solver_configuration=self._solver.config,
                friction_differences=self._friction_differences(),
            )
        self._state = State(self._state.positions, self._state.velocity)
        self._start_observing()

    @property
    def _held_vertices(self) -> NDArray[numpy.int64]:
        """
        The indices of the vertices any body holds, in the order of :attr:`grips`.
        """
        return numpy.concatenate(
            [numpy.empty(0, dtype=numpy.int64), *(grip.vertices for grip in self.grips)]
        )

    # %% simulating

    def _simulate(
        self, *, model: mujoco.MjModel, data: mujoco.MjData, step_count: int
    ) -> None:
        previous_poses, self._geom_poses = (
            self._geom_poses,
            self._poses_of_every_geom(data=data),
        )
        if self._is_at_rest and not self._is_disturbed(
            previous_poses=previous_poses, model=model, data=data
        ):
            return
        self._is_at_rest = False
        start = time.perf_counter()
        approaching = SceneColliders.geoms_near(
            model=model,
            data=data,
            positions=self.positions,
            clearance=self.waking_distance,
        )
        known_geom_ids = numpy.union1d(self._colliders.geom_ids, self._holding_geom_ids)
        holding_geom_ids = self._find_holding_geoms(model=model)
        if not (
            numpy.isin(approaching, known_geom_ids).all()
            and numpy.array_equal(holding_geom_ids, self._holding_geom_ids)
        ):
            self._holding_geom_ids = holding_geom_ids
            self._choose_colliders(
                model=model, data=data, distance=self.collider_distance
            )
        self._solver.step_many(
            self._state,
            self._controls(
                previous_poses=previous_poses,
                held_points=self._held_points(model=model, data=data),
                step_count=step_count,
            ),
        )
        self._last_displacements = self._state.velocity * self.step_size
        self._geom_poses_one_step_ago = (
            previous_poses + (step_count - 1) * self._geom_poses
        ) / step_count
        self._even_out_velocities(duration=step_count * self.step_size)
        self._read_state(step_count=step_count)
        self.computing_time += time.perf_counter() - start

    def _find_holding_geoms(self, *, model: mujoco.MjModel) -> NDArray[numpy.int64]:
        """
        :param model: The model of the scene.
        :return: The geoms of the holders that are about as close to the vertices held
            as geoms get to cloth they touch, and those that held cloth before and have
            not left it yet.
        """
        if self.grips:
            hands = numpy.concatenate(
                [
                    self._bodies_of_hand(
                        model=model, holder_id=model.body(grip.body_name).id
                    )
                    for grip in self.grips
                ]
            )
            is_of_hand = numpy.isin(model.geom_bodyid[self._colliders.geom_ids], hands)
            candidates = self._colliders.geom_ids[is_of_hand]
            points, reach = (
                self.positions[self._held_vertices],
                self.contact_search_distance,
            )
            kept = self._holding_geom_ids
        else:
            candidates = self._holding_geom_ids
            points, reach = self.positions, self.contact_distance
            kept = numpy.empty(0, dtype=numpy.int64)
        if len(candidates) == 0:
            return kept
        distances = SceneColliders.from_geoms(
            model=model, geom_ids=candidates
        ).distances(points=points, poses=self._geom_poses[candidates])
        return numpy.union1d(kept, candidates[distances < reach])

    @staticmethod
    def _bodies_of_hand(
        *, model: mujoco.MjModel, holder_id: int
    ) -> NDArray[numpy.int64]:
        """
        :param model: The model of the scene.
        :param holder_id: The id of a body holding cloth.
        :return: The ids of the bodies fixed to it and of all that move along with
            them, such as fingers, or its own id if it is fixed to the world.
        """
        palm_id = model.body_weldid[holder_id]
        if palm_id == 0:
            return numpy.array([holder_id])
        is_of_hand = numpy.zeros(model.nbody, dtype=bool)
        is_of_hand[palm_id] = True
        # a body comes after its parent
        for body_id in range(palm_id + 1, model.nbody):
            is_of_hand[body_id] = is_of_hand[model.body_parentid[body_id]]
        return numpy.flatnonzero(is_of_hand)

    def _even_out_velocities(
        self, *, duration: float, largest_share: float = 0.05
    ) -> None:
        """
        Let the velocity spread through the cloth, keeping its momentum.

        :param duration: For how long, in seconds.
        :param largest_share: Which part of the difference between two neighbours may be
            evened out at once.

        .. note:: On a mesh of even triangles a vertex has six neighbours, whose mean
            differs from it by the Laplacian times a quarter of the squared edge length.
        """
        share = (
            self.velocity_diffusivity * duration * 4 / (6 * self._mean_edge_length**2)
        )
        round_count = math.ceil(share / largest_share)
        first, second = self._neighbours.T
        mass = self._model.vertex_mass[:, None]
        exchanged_mass = (
            torch.minimum(mass[first], mass[second]) * share / max(round_count, 1)
        )
        velocity = self._state.velocity
        for _ in range(round_count):
            momentum = exchanged_mass * (velocity[second] - velocity[first])
            velocity = (
                velocity
                + torch.zeros_like(velocity)
                .index_add(0, first, momentum)
                .index_add(0, second, -momentum)
                / mass
            )
        self._state.velocity = velocity

    def _is_disturbed(
        self,
        *,
        previous_poses: NDArray[numpy.float64],
        model: mujoco.MjModel,
        data: mujoco.MjData,
        smallest_motion: float = 1e-6,
    ) -> bool:
        """
        :param previous_poses: Where every geom was.
        :param model: The model of the scene.
        :param data: The state the scene is in.
        :param smallest_motion: From which change of its pose on a geom has moved.
        :return: Whether a geom close to the cloth moved.
        """
        near = SceneColliders.geoms_near(
            model=model,
            data=data,
            positions=self.positions,
            clearance=self.waking_distance,
        )
        motions = numpy.abs(self._geom_poses[near] - previous_poses[near])
        return bool((motions > smallest_motion).any())

    def _held_points(
        self, *, model: mujoco.MjModel, data: mujoco.MjData
    ) -> NDArray[numpy.float64]:
        """
        :param model: The model holding the bodies.
        :param data: The state they are in.
        :return: Where the held vertices belong, in the order of :attr:`grips`.
        """
        return numpy.concatenate(
            [
                numpy.empty((0, 3)),
                *(grip.world_P_vertices(model=model, data=data) for grip in self.grips),
            ]
        )

    def _controls(
        self,
        *,
        previous_poses: NDArray[numpy.float64],
        held_points: NDArray[numpy.float64],
        step_count: int,
    ) -> list[Control]:
        """
        :param previous_poses: Where every geom was after the last step.
        :param held_points: Where the held vertices belong after these steps.
        :param step_count: How many steps to take.
        :return: What moves the cloth in each of the steps, going from where it was to
            where it is now in equal parts.
        """
        shares = numpy.linspace(0, 1, step_count + 1)
        geom_ids = self._colliders.geom_ids
        surfaces = [
            self._place_colliders(
                poses=(1 - share) * previous_poses[geom_ids]
                + share * self._geom_poses[geom_ids]
            )
            for share in shares
        ]
        previous_points = self.positions[self._held_vertices]
        return [
            Control(
                body_current=surfaces[step],
                body_next=surfaces[step + 1],
                pin_targets=(
                    self._to_nedo_points(
                        points=(1 - shares[step + 1]) * previous_points
                        + shares[step + 1] * held_points
                    )
                    if len(held_points)
                    else None
                ),
            )
            for step in range(step_count)
        ]

    def _place_colliders(self, *, poses: NDArray[numpy.float64]) -> torch.Tensor:
        """
        :param poses: The pose of each collider, see :meth:`_poses_of_every_geom`.
        :return: Where NeDO finds the vertices of the colliders.
        """
        rotations = self._to_tensor(
            values=self.nedo_R_world @ poses[:, :9].reshape(-1, 3, 3)
        )
        translations = self._to_nedo_points(points=poses[:, 9:])
        owners = self._collider_vertex_owners
        return (
            torch.einsum("vij,vj->vi", rotations[owners], self._collider_vertices)
            + translations[owners]
        )

    def _read_state(self, *, step_count: int) -> None:
        """
        Copy the cloth from the GPU.

        :param step_count: How many steps were taken since the last copy.
        :raises ClothSimulationDivergedError: If the positions are not finite.
        """
        self.positions = (
            self._state.positions.double().cpu().numpy() @ self.nedo_R_world
            + self._origin
        )
        self.velocities = (
            self._state.velocity.double().cpu().numpy() @ self.nedo_R_world
        )
        if not numpy.isfinite(self.positions).all():
            raise ClothSimulationDivergedError(simulated_time=self.simulated_time)
        self._observed_step_count += step_count
        if self._observed_step_count * self.step_size < self.resting_time:
            return
        drifts = numpy.linalg.norm(self.positions - self._observed_positions, axis=1)
        self._start_observing()
        # a few vertices trembling in a crease do not keep the cloth awake
        self._is_at_rest = (
            numpy.percentile(drifts, 99) < self.resting_distance and not self.grips
        )

    def _start_observing(self) -> None:
        """
        Start another check for the cloth being at rest.
        """
        self._is_at_rest = False
        self._observed_positions = self.positions
        self._observed_step_count = 0

    def _compute_grip_forces(self) -> NDArray[numpy.float64]:
        positions = self._state.positions
        # without motion between these positions, what remains is weight and elasticity
        gradient = self._solver.energy.gradient(
            positions, positions, positions, cloth_pairs=None
        )
        held = torch.as_tensor(self._held_vertices, device=self.device)
        return -gradient[held].double().cpu().numpy() @ self.nedo_R_world

    def pressing_force(self, *, body_name: str) -> NDArray[numpy.float64]:
        """
        :param body_name: The name of a body.
        :return: The force cloth pushes this body away with, in newtons in the world's
            axes, without friction.

        .. note:: The solver leaves contacts some 10 µm off, which matters little for
            cloth pressed firmly but can double the force of cloth that merely lies
            there.
        """
        is_of_body = (
            self._body_ids_of_surfaces == self._prepared_model.body(body_name).id
        )
        if not is_of_body.any():
            return numpy.zeros(3)
        planes, loads = self._compute_contacts()
        forces = -(loads[..., None] * planes.collision_normals).sum(dim=0)
        return self._to_world_vectors(vectors=forces)[is_of_body].sum(axis=0)

    @property
    def _body_ids_of_surfaces(self) -> NDArray[numpy.int64]:
        """
        The id of the body each connected surface of the colliders belongs to.
        """
        if self._collider_query is None:
            return numpy.empty(0, dtype=numpy.int64)
        geom_ids = self._colliders.geom_ids[self._surface_owners]
        return self._prepared_model.geom_bodyid[geom_ids]

    def _compute_contacts(self) -> tuple[ContactPlanes, torch.Tensor]:
        """
        :return: Where each vertex is closest to each connected surface of the
            colliders, and the force they push each other away with, in newtons.
        """
        geom_ids = self._colliders.geom_ids
        surfaces = [
            self._place_colliders(poses=poses[geom_ids])
            for poses in (self._geom_poses, self._geom_poses_one_step_ago)
        ]
        positions = self._state.positions
        planes = self._collider_query.allocate_planes(len(positions), self.device)
        self._collider_query.query_into(
            positions, *surfaces, planes, max_dist=self.contact_distance
        )
        gaps = (
            (positions[:, None] - planes.collision_points) * planes.collision_normals
        ).sum(dim=-1)
        penetrations = (self.contact_distance - gaps).clamp_min(0)
        return planes, (
            self.contact_stiffness * penetrations.square() / self.contact_distance
        )

    def _compute_contact_loads(
        self, *, model: mujoco.MjModel, data: mujoco.MjData
    ) -> list[BodyLoad]:
        """
        Differs from the base in computing what the cloth pushes with, if
        :attr:`pushes_bodies`.
        """
        body_ids = self._body_ids_of_surfaces
        can_move = model.body_weldid[body_ids] != 0
        if not (self.pushes_bodies and can_move.any()):
            return []
        planes, loads = self._compute_contacts()
        forces = self._compute_drag(planes=planes, loads=loads)
        forces -= loads[..., None] * planes.collision_normals
        centres = self._to_nedo_points(points=data.xipos[body_ids])
        torques = torch.linalg.cross(planes.collision_points - centres, forces)
        return [
            BodyLoad(body_id=int(body_id), force=force, torque=torque)
            for body_id, force, torque in zip(
                body_ids[can_move],
                self._to_world_vectors(vectors=forces.sum(dim=0))[can_move],
                self._to_world_vectors(vectors=torques.sum(dim=0))[can_move],
            )
        ]

    def _compute_drag(
        self, *, planes: ContactPlanes, loads: torch.Tensor
    ) -> torch.Tensor:
        """
        :param planes: Where each vertex is closest to each connected surface of the
            colliders.
        :param loads: The force they push each other away with, in newtons.
        :return: The friction each vertex drags each surface along with, in newtons in
            NeDO's frame.
        """
        normals = planes.collision_normals
        slip = self._last_displacements[:, None] - planes.collision_displacement
        slip = slip - (slip * normals).sum(dim=-1, keepdim=True) * normals
        distance = slip.norm(dim=-1).clamp_min(1e-12)
        # fades out the way NeDO's own friction does
        ratio = (distance / (self.friction_fading_speed * self.step_size)).clamp_max(1)
        coefficients = self.friction + self._friction_differences()
        drag = coefficients * loads * ratio * (2 - ratio) / distance
        return drag[..., None] * slip

    # %% between the world and NeDO

    def _to_tensor(self, *, values: NDArray[numpy.float64]) -> torch.Tensor:
        """
        :param values: Any numbers.
        :return: The same on the GPU, in NeDO's precision.
        """
        return torch.as_tensor(
            numpy.ascontiguousarray(values), dtype=torch.float32, device=self.device
        )

    def _to_world_vectors(self, *, vectors: torch.Tensor) -> NDArray[numpy.float64]:
        """
        :param vectors: Vectors in NeDO's frame.
        :return: The same in the world's axes.
        """
        return vectors.double().cpu().numpy() @ self.nedo_R_world

    def _to_nedo_points(self, *, points: NDArray[numpy.float64]) -> torch.Tensor:
        """
        :param points: Points in the world.
        :return: The same points where NeDO computes with them.
        """
        return self._to_tensor(values=(points - self._origin) @ self.nedo_R_world.T)
