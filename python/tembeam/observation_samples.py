"""Owned, read-only exports of existing observation hits (no particle transport).

The executable plane is its existing :class:`ObservationPlane` local z=0
rectangle with its :class:`RigidTransform`. This adapter does not create a new
plane, trace a ray, locate a crossing, interpolate a trajectory, or resample a
source. In particular, localization accuracy is inherited, not upgraded.

Weights retain the engine convention: positive numbers of represented physical
particles, NOT probability-normalized survivors and NOT complex amplitudes.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from types import MappingProxyType
from typing import Literal, Mapping

import numpy as np
from pydantic import TypeAdapter

from .components import ObservationPlane
from .plane_current_density import PlaneCrossingSampleSI, PlaneCurrentSourceSampleSI
from .reports import SimulationResult
from .sources import ExplicitParticleSource, ParticleSource
from .units import si_value


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _owned_readonly(values, dtype=np.float64, shape=None):
    array = np.array(values, dtype=dtype, copy=True)
    if shape is not None:
        array = array.reshape(shape)
    # The export owns its immutable byte buffer. Unlike merely clearing the
    # ndarray flag on an owning allocation, users cannot re-enable writes.
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _finite_weight_sum(values):
    try:
        total = math.fsum(values)
    except OverflowError as error:
        raise ValueError('Source weight total overflow; finite export accounting required') from error
    if not math.isfinite(total):
        raise ValueError('Source weight total must remain finite')
    return total


def _finite_bounds(value, name, shape):
    if hasattr(value, 'units'):
        raise ValueError(f'{name} is explicitly SI; quantities are not accepted')
    objects = np.asarray(value, dtype=object)
    if any(isinstance(item, (bool, np.bool_)) or hasattr(item, 'units') for item in objects.flat):
        raise ValueError(f'{name} must not contain booleans or quantities')
    raw = np.asarray(value)
    if raw.dtype.kind not in 'iuf' or raw.shape != shape:
        raise ValueError(f'{name} must contain real finite SI bounds with shape {shape}')
    bounds = raw.astype(float)
    if not np.all(np.isfinite(bounds)) or np.any(bounds[..., 1] <= bounds[..., 0]):
        raise ValueError(f'{name} bounds must be finite and strictly increasing')
    return bounds


@dataclass(frozen=True)
class ObservationSamples:
    """An export container, not a replacement event/source/frame schema.

    Selected arrays use recorded event order. Launched arrays and ledger entries
    use ascending source_sample_id. selected_event_indices address the original
    result.observation_hits list. Initial contacts, if explicitly included, are
    labeled in hit_kinds; they are not certified directed crossings.
    """

    observation_plane: str
    source_sample_ids: np.ndarray
    weights: np.ndarray
    charges_c: np.ndarray
    times_s: np.ndarray
    positions_m: np.ndarray
    local_positions_m: np.ndarray
    momenta_kg_m_s: np.ndarray
    local_momenta_kg_m_s: np.ndarray
    normal_momentum_kg_m_s: np.ndarray
    normal_position_residual_m: np.ndarray
    selected_event_indices: np.ndarray
    hit_kinds: tuple[str, ...]
    launched_source_sample_ids: np.ndarray
    launched_weights: np.ndarray
    launched_charges_c: np.ndarray
    launched_initial_times_s: np.ndarray
    launched_initial_positions_m: np.ndarray
    launched_initial_momenta_kg_m_s: np.ndarray
    cohort_classification: tuple[str, ...]
    frame: Mapping
    selection: Mapping
    ledger: Mapping
    provenance: Mapping
    capabilities: Mapping

    def arrays(self) -> dict[str, np.ndarray]:
        """Numeric read-only arrays suitable for an explicit caller-owned NPZ."""
        return {field.name: getattr(self, field.name) for field in fields(self)
                if isinstance(getattr(self, field.name), np.ndarray)}

    def metadata(self) -> dict:
        """Return a detached JSON-serializable metadata copy (no file writes)."""
        return {'schema': 'tembeam.recorded_observation_samples.v1',
            'observation_plane': self.observation_plane,
            'hit_kinds': list(self.hit_kinds), 'cohort_classification': list(self.cohort_classification),
            **{name: _plain(getattr(self, name)) for name in
               ('frame', 'selection', 'ledger', 'provenance', 'capabilities')}}

    def current_density_inputs(self):
        """Return independent existing SI input models for the current API.

        Only a complete unique directed-hit set is convertible. Filtered hits,
        tangent contacts and initial contacts would otherwise be relabeled as
        "never_crossed" or genuine crossings by the older current API. The
        returned models are fresh copies. No additional factors are applied.
        """
        excluded = ('initial_contact_excluded', 'zero_normal_momentum', 'outside_time_gate',
                    'direction_excluded', 'outside_crop')
        if 'initial_contact' in self.hit_kinds or any(self.ledger[name]['count'] for name in excluded):
            raise ValueError('Current-density conversion requires the full unique directed-hit set; contacts or selection exclusions must retain their separate ledger')
        sources = tuple(PlaneCurrentSourceSampleSI(
            source_sample_id=int(identifier), charge_c=float(charge), weight=float(weight))
            for identifier, charge, weight in zip(self.launched_source_sample_ids,
                self.launched_charges_c, self.launched_weights, strict=True))
        crossings = tuple(PlaneCrossingSampleSI(source_sample_id=int(identifier),
            time_s=float(time), local_position_xy_m=tuple(position[:2]),
            normal_momentum_kg_m_s=float(normal))
            for identifier, time, position, normal in zip(self.source_sample_ids,
                self.times_s, self.local_positions_m, self.normal_momentum_kg_m_s, strict=True))
        return sources, crossings


def export_observation_samples(
    result: SimulationResult,
    observation_plane: str,
    *,
    crop_xy_m=None,
    time_gate_s=None,
    direction: Literal['both', 'positive', 'negative'] = 'both',
    include_initial_contacts: bool = False,
) -> ObservationSamples:
    """Export selected recorded hits, with a disjoint complete-cohort ledger.

    ``crop_xy_m=((xmin,xmax),(ymin,ymax))`` is a CLOSED local-XY crop within the
    original finite rectangle. ``time_gate_s=(start,end)`` is LEFT-closed,
    RIGHT-open in recorded global coordinate time. Bare bounds are explicitly
    SI; quantities, booleans, complex values and nonfinite values are rejected.

    Repeated per-source hits on this plane are rejected BEFORE selection; no
    implicit first/last-pass rule is invented. Initial-state contacts are
    identified by exact equality to the source's retained initial time/state,
    and excluded by default. A same-time inconsistent state is an error, not a
    crossing. Zero normal momentum is always excluded (no directed crossing).

    "not_recorded" means no retained event on this finite plane. It does NOT
    assert physical loss, failure to cross its infinite supporting plane, or a
    complete detector acceptance. Filters never renormalize remaining weights.
    """
    if not isinstance(result, SimulationResult):
        raise TypeError('result must be an existing SimulationResult; deserialize it first')
    if not isinstance(observation_plane, str) or not observation_plane.strip():
        raise ValueError('observation_plane must be a nonempty component name')
    if direction not in ('both', 'positive', 'negative'):
        raise ValueError('direction must be both, positive, or negative')
    if type(include_initial_contacts) is not bool:
        raise ValueError('include_initial_contacts must be a boolean')
    # Validate a deep value snapshot, not the mutable model instance shortcut.
    # This also reuses result-level source hashes, event causality and exact
    # component-local coordinate binding without modifying reports.py.
    snapshot = SimulationResult.model_validate(result.model_dump(mode='python'))
    serialized = json.dumps(snapshot.model_dump(mode='json'), sort_keys=True,
                            separators=(',', ':'), allow_nan=False)
    components = snapshot.provenance.complete_input.get('components')
    if not isinstance(components, list) or any(not isinstance(item, dict) for item in components):
        raise ValueError('Validated complete_input must declare component payloads')
    names = [item.get('name') for item in components]
    if len(names) != len(set(names)):
        raise ValueError('Complete-input component names must be unique')
    candidates = [item for item in components if item.get('name') == observation_plane]
    if len(candidates) != 1 or candidates[0].get('type') != 'observation_plane':
        raise ValueError('Unknown observation plane')
    plane = ObservationPlane.model_validate(candidates[0])
    if not plane.enabled:
        raise ValueError('Observation plane is disabled')
    if plane.normal != (0.0, 0.0, 1.0):
        raise ValueError('Unsupported local plane normal: orient local +z using RigidTransform')
    rotation = plane.transform.rotation_matrix_local_to_global()
    origin = plane.transform.translation_global_m()
    half_extent = np.array([si_value(value, 'meter') for value in plane.half_extent])
    crop = None if crop_xy_m is None else _finite_bounds(crop_xy_m, 'crop_xy_m', (2, 2))
    gate = None if time_gate_s is None else _finite_bounds(time_gate_s, 'time_gate_s', (2,))
    if crop is not None and (np.any(crop[:, 0] < -half_extent) or np.any(crop[:, 1] > half_extent)):
        raise ValueError('crop_xy_m must be a subset of the original finite plane')

    trajectories = {trajectory.source_sample_id: trajectory for trajectory in snapshot.trajectories}
    identifiers = sorted(trajectories)
    if not identifiers:
        raise ValueError('Observation export requires the retained complete launched cohort')
    source_definition = snapshot.provenance.complete_input.get('source')
    # Legacy results can lack an attestation; their declared source is still
    # required and validated through the EXISTING union, never guessed.
    try:
        source = TypeAdapter(ParticleSource).validate_python(source_definition)
    except ValueError as error:
        raise ValueError('Complete source declaration is unavailable or invalid') from error
    explicit_charges = {}
    if isinstance(source, ExplicitParticleSource):
        declared_ids = [particle.source_sample_id for particle in source.particles]
        if len(declared_ids) != len(set(declared_ids)):
            raise ValueError('Declared explicit source IDs must be unique')
        if set(declared_ids) != set(identifiers):
            raise ValueError('Declared explicit source IDs do not match launched trajectories')
        for particle in source.particles:
            trajectory = trajectories[particle.source_sample_id]
            position = [si_value(value, 'meter') for value in particle.position]
            momentum = [si_value(value, 'kilogram * meter / second') for value in particle.momentum]
            if (trajectory.weight != particle.weight or trajectory.times_s[0] != si_value(particle.time, 'second')
                or not np.array_equal(trajectory.positions_m[0], position)
                or not np.array_equal(trajectory.momenta_kg_m_s[0], momentum)):
                raise ValueError('Declared explicit source initial state/weight does not match launched trajectories')
            explicit_charges[particle.source_sample_id] = si_value(particle.charge, 'coulomb')
    else:
        if set(identifiers) != set(range(source.particle_count)):
            raise ValueError('Declared generated source count/IDs do not match launched trajectories')
        from .constants import ELECTRON_CHARGE_C
        explicit_charges = {identifier: ELECTRON_CHARGE_C for identifier in identifiers}
    if set(explicit_charges) != set(identifiers):
        raise ValueError('Complete source charge/ID cohort is unavailable or inconsistent')

    hits = [(index, hit) for index, hit in enumerate(snapshot.observation_hits)
            if hit.component_name == observation_plane]
    hit_ids = [hit.particle_id for _, hit in hits]
    if len(hit_ids) != len(set(hit_ids)):
        raise ValueError('Repeated source IDs on selected plane: explicit pass semantics required')
    if set(hit_ids)-set(identifiers):
        raise ValueError('Observation hits reference unknown source IDs')
    categories = ('not_recorded', 'initial_contact_excluded', 'zero_normal_momentum',
                  'outside_time_gate', 'direction_excluded', 'outside_crop', 'included')
    classification = {identifier: 'not_recorded' for identifier in identifiers}
    selected = []
    for index, hit in hits:
        trajectory = trajectories[hit.particle_id]
        is_initial = hit.time_s == trajectory.times_s[0]
        if is_initial:
            if (not np.array_equal(hit.position_m, trajectory.positions_m[0])
                or not np.array_equal(hit.momentum_kg_m_s, trajectory.momenta_kg_m_s[0])
                or hit.local_position_m[2] != 0.0):
                raise ValueError('Same-time initial observation contact has inconsistent initial state')
        try:
            with np.errstate(over='raise', invalid='raise'):
                local_momentum = rotation.T@np.asarray(hit.momentum_kg_m_s)
                normal_momentum = float(np.dot(hit.momentum_kg_m_s, rotation[:, 2]))
        except FloatingPointError as error:
            raise ValueError('Recorded momentum transform overflow; derived values must remain finite') from error
        if not np.all(np.isfinite(local_momentum)) or not math.isfinite(normal_momentum):
            raise ValueError('Recorded momentum transform produced nonfinite derived values')
        if is_initial and not include_initial_contacts:
            category = 'initial_contact_excluded'
        elif normal_momentum == 0.0:
            category = 'zero_normal_momentum'
        elif gate is not None and not gate[0] <= hit.time_s < gate[1]:
            category = 'outside_time_gate'
        elif (direction == 'positive' and normal_momentum < 0.0) or (direction == 'negative' and normal_momentum > 0.0):
            category = 'direction_excluded'
        elif crop is not None and (np.any(np.asarray(hit.local_position_m[:2]) < crop[:, 0])
                                  or np.any(np.asarray(hit.local_position_m[:2]) > crop[:, 1])):
            category = 'outside_crop'
        else:
            category = 'included'
            selected.append((index, hit, local_momentum, normal_momentum,
                             'initial_contact' if is_initial else 'directed_recorded_hit'))
        classification[hit.particle_id] = category

    weight_sum = _finite_weight_sum(trajectories[identifier].weight for identifier in identifiers)
    ledger = {category: {'count': sum(classification[i] == category for i in identifiers),
        'weight': _finite_weight_sum(trajectories[i].weight for i in identifiers if classification[i] == category),
        'source_sample_ids': [i for i in identifiers if classification[i] == category]} for category in categories}
    ledger.update(launched_count=len(identifiers), launched_weight=weight_sum,
        recorded_hit_count=len(hits), recorded_hit_weight=_finite_weight_sum(trajectories[i].weight for i in hit_ids),
        weight_balance_residual=weight_sum-_finite_weight_sum(ledger[category]['weight'] for category in categories),
        precedence=categories, weight_convention='positive_number_of_represented_physical_particles',
        not_recorded_is_physical_loss=False, renormalized=False,
        incidence_cosine_or_velocity_factor_applied=False)
    sampling = snapshot.provenance.source_sampling
    descriptor = None if sampling is None else sampling.model_dump(mode='json')
    provenance = {'source': 'recorded_observation_hits',
        'localization_provenance': 'inherited_from_result_not_recomputed',
        'input_snapshot_sha256': hashlib.sha256(serialized.encode('utf-8')).hexdigest(),
        'input_snapshot_hash_contract': 'sha256_sorted_compact_json_validated_result_utf8',
        'result_provenance': snapshot.provenance.model_dump(mode='json'),
        'result_validity': snapshot.validity.model_dump(mode='json'),
        'source_sampling': descriptor,
        'source_configuration_sha256': None if descriptor is None else descriptor.get('source_configuration_sha256'),
        'sample_manifest_sha256': None if descriptor is None else descriptor.get('sample_manifest_sha256'),
        'physical_distribution_identity': None,
        'physical_distribution_equivalence': 'UNKNOWN; complete configuration and sampled-cohort hashes are not sampler-independent distribution identities',
        'missing_identity_policy': 'Unavailable legacy attestations remain None; no source resampling or replacement digest'}
    count = len(selected)
    return ObservationSamples(observation_plane=observation_plane,
        source_sample_ids=_owned_readonly([hit.particle_id for _, hit, *_ in selected], np.uint64),
        weights=_owned_readonly([trajectories[hit.particle_id].weight for _, hit, *_ in selected]),
        charges_c=_owned_readonly([explicit_charges[hit.particle_id] for _, hit, *_ in selected]),
        times_s=_owned_readonly([hit.time_s for _, hit, *_ in selected]),
        positions_m=_owned_readonly([hit.position_m for _, hit, *_ in selected], shape=(count, 3)),
        local_positions_m=_owned_readonly([hit.local_position_m for _, hit, *_ in selected], shape=(count, 3)),
        momenta_kg_m_s=_owned_readonly([hit.momentum_kg_m_s for _, hit, *_ in selected], shape=(count, 3)),
        local_momenta_kg_m_s=_owned_readonly([local for _, _, local, _, _ in selected], shape=(count, 3)),
        normal_momentum_kg_m_s=_owned_readonly([normal for _, _, _, normal, _ in selected]),
        normal_position_residual_m=_owned_readonly([hit.local_position_m[2] for _, hit, *_ in selected]),
        selected_event_indices=_owned_readonly([index for index, *_ in selected], np.int64),
        hit_kinds=tuple(kind for *_, kind in selected),
        launched_source_sample_ids=_owned_readonly(identifiers, np.uint64),
        launched_weights=_owned_readonly([trajectories[i].weight for i in identifiers]),
        launched_charges_c=_owned_readonly([explicit_charges[i] for i in identifiers]),
        launched_initial_times_s=_owned_readonly([trajectories[i].times_s[0] for i in identifiers]),
        launched_initial_positions_m=_owned_readonly([trajectories[i].positions_m[0] for i in identifiers]),
        launched_initial_momenta_kg_m_s=_owned_readonly([trajectories[i].momenta_kg_m_s[0] for i in identifiers]),
        cohort_classification=tuple(classification[i] for i in identifiers),
        frame=_freeze({'origin_m': origin.tolist(), 'u_axis_global': rotation[:, 0].tolist(),
            'v_axis_global': rotation[:, 1].tolist(), 'normal_global': rotation[:, 2].tolist(),
            'half_extent_m': half_extent.tolist(), 'coordinate_frame': 'original_component_local_xy',
            'plane_normal_local': plane.normal, 'normal_residual_snapped': False}),
        selection=_freeze({'crop_xy_m': None if crop is None else crop.tolist(),
            'crop_boundary': 'closed', 'time_gate_s': None if gate is None else gate.tolist(),
            'time_gate_boundary': 'left_closed_right_open', 'direction': direction,
            'include_initial_contacts': include_initial_contacts, 'zero_normal_momentum': 'excluded'}),
        ledger=_freeze(ledger), provenance=_freeze(provenance), capabilities=_freeze({
            'postprocessing_only': True, 'creates_new_crossings': False, 'resamples_source': False,
            'recomputes_localization': False, 'localization_certified_by_exporter': False,
            'backend_parity_certified_by_exporter': False, 'transports_particles': False,
            'wave_or_coherence_inferred': False, 'density_or_detector_response_computed': False,
            'missing_event_cause_inferred': False,
            'limitations': ['Only retained hits on one original finite plane are available.',
                'Initial contacts and finite-step localization are not exact analytical crossings.',
                'Selection weights are never survivor-normalized; no sampling/model uncertainty is certified.',
                'Backend precision, approximation and validity records are inherited without promotion.']}))
