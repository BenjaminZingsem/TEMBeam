"""Minimal deterministic particle-source models."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Annotated, Any, Literal, Union

import numpy as np
from pydantic import (
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    TypeAdapter,
    field_validator,
    model_validator,
)

from .analytical import momentum_magnitude_from_kinetic_energy
from .base import StrictModel
from .constants import ELECTRON_CHARGE_C, ELECTRON_MASS_KG
from .particles import ParticleState
from .units import (
    Angle,
    ElectricCharge,
    ElectricCurrent,
    Energy,
    Length,
    Time,
    quantity_type,
    si_value,
    u,
)


Frequency = quantity_type("hertz", "frequency")
_StrictFiniteFloat = Annotated[
    StrictFloat,
    Field(allow_inf_nan=False),
]
_TEMPORAL_RNG_CONTRACT_VERSION = 1
_TEMPORAL_RNG_STREAMS = {
    "continuous_poisson_count": 1,
    "continuous_arrival_time": 2,
    "pulse_bunch_jitter": 3,
    "pulse_profile_time": 4,
}


@dataclass(frozen=True, slots=True)
class _SampledSourceBatch:
    particles: list[ParticleState]
    descriptor: dict[str, Any]


def _normalised(direction: tuple[float, float, float]) -> np.ndarray:
    vector = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("source direction must be a finite non-zero vector")
    return vector / norm


class FiniteEnsembleRepresentation(StrictModel):
    type: Literal["finite_ensemble"] = "finite_ensemble"
    interpretation: Literal["physical_particles", "macroparticles"] = "physical_particles"


class ContinuousBeamRepresentation(StrictModel):
    type: Literal["continuous_beam"] = "continuous_beam"
    observation_time: Time
    statistical_model: Literal["steady_state", "poisson_arrivals", "user_distribution"] = (
        "steady_state"
    )
    representative_particle_count: int = Field(gt=0)

    @field_validator("observation_time")
    @classmethod
    def observation_time_is_positive(cls, value):
        if si_value(value, "second") <= 0.0:
            raise ValueError("continuous-beam observation time must be positive")
        return value


class PulsedBunchRepresentation(StrictModel):
    type: Literal["pulsed_bunch"] = "pulsed_bunch"
    bunch_charge: ElectricCharge
    pulse_duration_fwhm: Time
    temporal_profile: Literal["gaussian", "uniform", "tabulated"] = "gaussian"
    repetition_rate: Frequency | None = None
    timing_jitter_rms: Time | None = None
    representative_particle_count: int = Field(gt=0)

    @model_validator(mode="after")
    def pulse_parameters_are_physical(self) -> "PulsedBunchRepresentation":
        if si_value(self.bunch_charge, "coulomb") <= 0.0:
            raise ValueError("pulsed-bunch charge must be positive")
        if si_value(self.pulse_duration_fwhm, "second") <= 0.0:
            raise ValueError("pulse duration must be positive")
        if self.repetition_rate is not None and si_value(self.repetition_rate, "hertz") <= 0.0:
            raise ValueError("repetition rate must be positive")
        if self.timing_jitter_rms is not None and si_value(self.timing_jitter_rms, "second") < 0.0:
            raise ValueError("timing jitter cannot be negative")
        return self


BeamRepresentation = Annotated[
    Union[FiniteEnsembleRepresentation, ContinuousBeamRepresentation, PulsedBunchRepresentation],
    Field(discriminator="type"),
]


_SOURCE_SAMPLE_MANIFEST_CONTRACT = (
    "little_endian_u64_ids_then_f64_times_weights_positions_m_"
    "momenta_kg_m_s_charges_c_masses_kg"
)
_SOURCE_CONFIGURATION_CONTRACT = (
    "canonical_json_utf8_sorted_keys_compact_units_normalized_source_model_v1"
)
_DESCRIPTOR_PAYLOAD_CONTRACT = (
    "canonical_json_utf8_sorted_keys_compact_without_descriptor_payload_sha256_v1"
)
_TEMPORAL_RNG_NAME = "numpy_pcg64dxsm_domain_separated_v1"


def _canonical_json_sha256(prefix: bytes, payload: Any) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(prefix + encoded).hexdigest()


def _source_configuration_sha256(source_configuration: dict[str, Any]) -> str:
    return _canonical_json_sha256(
        b"tembeam.source_configuration.v1\0",
        source_configuration,
    )


def _descriptor_payload_sha256(payload: dict[str, Any]) -> str:
    hashed_payload = dict(payload)
    hashed_payload.pop("descriptor_payload_sha256", None)
    return _canonical_json_sha256(
        b"tembeam.source_sampling_descriptor_payload.v1\0",
        hashed_payload,
    )


def _sampling_close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=2.0e-13, abs_tol=np.finfo(np.float64).tiny)


class _SourceSamplingSummaryBase(StrictModel):
    descriptor_version: Literal["tembeam.source_sampling.v1"] = (
        "tembeam.source_sampling.v1"
    )
    computational_particle_count: StrictInt = Field(gt=0)
    source_sample_ids_unique: Literal[True] = True
    weight_convention: Literal[
        "positive_number_of_represented_physical_particles"
    ] = "positive_number_of_represented_physical_particles"
    total_represented_physical_particle_count: _StrictFiniteFloat = Field(gt=0.0)
    signed_total_represented_charge_c: _StrictFiniteFloat
    uniform_weight: StrictBool
    minimum_weight: _StrictFiniteFloat = Field(gt=0.0)
    maximum_weight: _StrictFiniteFloat = Field(gt=0.0)
    minimum_emission_time_s: _StrictFiniteFloat
    maximum_emission_time_s: _StrictFiniteFloat
    mean_emission_time_s: _StrictFiniteFloat
    numpy_version: str = Field(min_length=1)
    root_random_seed: StrictInt = Field(ge=0, le=2**64 - 1)
    sample_manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_manifest_contract: Literal[_SOURCE_SAMPLE_MANIFEST_CONTRACT] = (
        _SOURCE_SAMPLE_MANIFEST_CONTRACT
    )
    source_configuration_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    source_configuration_contract: Literal[_SOURCE_CONFIGURATION_CONTRACT] | None = (
        None
    )
    descriptor_payload_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    descriptor_payload_contract: Literal[_DESCRIPTOR_PAYLOAD_CONTRACT] | None = None

    @model_validator(mode="after")
    def common_ranges_are_self_consistent(self) -> "_SourceSamplingSummaryBase":
        if (self.source_configuration_sha256 is None) != (
            self.source_configuration_contract is None
        ):
            raise ValueError(
                "source configuration digest and contract must be present together"
            )
        if (
            self.descriptor_payload_sha256 is not None
            and self.descriptor_payload_contract is None
        ):
            raise ValueError(
                "descriptor payload digest requires its hashing contract"
            )
        if self.descriptor_payload_sha256 is not None:
            expected_descriptor_digest = _descriptor_payload_sha256(
                self.model_dump(mode="json")
            )
            if self.descriptor_payload_sha256 != expected_descriptor_digest:
                raise ValueError(
                    "source-sampling descriptor payload digest is inconsistent"
                )
        if self.minimum_weight > self.maximum_weight:
            raise ValueError("source-sampling minimum weight cannot exceed maximum weight")
        if self.minimum_emission_time_s > self.maximum_emission_time_s:
            raise ValueError(
                "source-sampling minimum emission time cannot exceed maximum emission time"
            )
        time_tolerance_s = 8.0 * max(
            math.ulp(self.minimum_emission_time_s),
            math.ulp(self.maximum_emission_time_s),
            math.ulp(self.mean_emission_time_s),
        )
        if not (
            self.minimum_emission_time_s - time_tolerance_s
            <= self.mean_emission_time_s
            <= self.maximum_emission_time_s + time_tolerance_s
        ):
            raise ValueError("source-sampling mean emission time must lie inside its range")
        lower_weight_sum = self.computational_particle_count * self.minimum_weight
        upper_weight_sum = self.computational_particle_count * self.maximum_weight
        if not np.isfinite(lower_weight_sum) or not np.isfinite(upper_weight_sum):
            raise ValueError("source-sampling weight range overflows float64")
        tolerance = 2.0e-13 * max(abs(lower_weight_sum), abs(upper_weight_sum), 1.0)
        if not (
            lower_weight_sum - tolerance
            <= self.total_represented_physical_particle_count
            <= upper_weight_sum + tolerance
        ):
            raise ValueError(
                "source-sampling represented count is inconsistent with particle weight range"
            )
        if self.uniform_weight and not _sampling_close(
            self.minimum_weight, self.maximum_weight
        ):
            raise ValueError("uniform source-sampling weight requires equal extrema")
        if not self.uniform_weight and _sampling_close(
            self.minimum_weight, self.maximum_weight
        ):
            raise ValueError(
                "nonuniform source-sampling weight requires distinct extrema"
            )
        if self.uniform_weight and not _sampling_close(
            self.total_represented_physical_particle_count,
            self.computational_particle_count * self.minimum_weight,
        ):
            raise ValueError(
                "uniform source-sampling represented count must equal particle_count*weight"
            )
        return self


class FiniteSourceSamplingSummary(_SourceSamplingSummaryBase):
    beam_representation: Literal["finite_ensemble"] = "finite_ensemble"
    temporal_rng: None = None
    rng_streams: dict[str, StrictInt] = Field(default_factory=dict)
    interpretation: Literal["physical_particles", "macroparticles"]
    temporal_sampling: Literal["source_declared_particle_times"] = (
        "source_declared_particle_times"
    )
    normalization: Literal["declared_particle_weights"] = "declared_particle_weights"

    @model_validator(mode="after")
    def finite_sampling_has_no_temporal_rng(self) -> "FiniteSourceSamplingSummary":
        if self.rng_streams:
            raise ValueError("finite source sampling cannot advertise temporal RNG streams")
        if self.interpretation == "physical_particles" and not (
            self.uniform_weight
            and _sampling_close(self.minimum_weight, 1.0)
            and _sampling_close(
                self.total_represented_physical_particle_count,
                float(self.computational_particle_count),
            )
        ):
            raise ValueError(
                "finite physical_particles require unit weight for every particle"
            )
        return self


class ContinuousSourceSamplingSummary(_SourceSamplingSummaryBase):
    beam_representation: Literal["continuous_beam"] = "continuous_beam"
    temporal_rng: Literal[_TEMPORAL_RNG_NAME] = _TEMPORAL_RNG_NAME
    rng_streams: dict[str, StrictInt]
    statistical_model: Literal["steady_state", "poisson_arrivals"]
    observation_time_s: _StrictFiniteFloat = Field(gt=0.0)
    emission_window_half_open_s: tuple[_StrictFiniteFloat, _StrictFiniteFloat]
    conventional_current_magnitude_a: _StrictFiniteFloat = Field(gt=0.0)
    expected_physical_electron_count: _StrictFiniteFloat = Field(gt=0.0)
    realized_or_expected_physical_electron_count: _StrictFiniteFloat = Field(gt=0.0)
    normalization: Literal[
        "exact_expected_charge_stratified_time_samples",
        "poisson_realized_charge_conditional_uniform_time_samples",
    ]
    arrival_process_scope: Literal["one_declared_observation_window"] = (
        "one_declared_observation_window"
    )

    @model_validator(mode="after")
    def continuous_normalization_is_self_consistent(
        self,
    ) -> "ContinuousSourceSamplingSummary":
        lower_s, upper_s = self.emission_window_half_open_s
        if upper_s <= lower_s or not _sampling_close(
            upper_s - lower_s, self.observation_time_s
        ):
            raise ValueError(
                "continuous source emission window must have the declared observation duration"
            )
        if not (
            lower_s <= self.minimum_emission_time_s
            and self.maximum_emission_time_s < upper_s
        ):
            raise ValueError(
                "continuous source samples must lie inside the declared half-open window"
            )
        expected_count = (
            self.conventional_current_magnitude_a
            * self.observation_time_s
            / abs(ELECTRON_CHARGE_C)
        )
        if not _sampling_close(expected_count, self.expected_physical_electron_count):
            raise ValueError("continuous source expected count must equal I*T/|q_e|")
        if not _sampling_close(
            self.realized_or_expected_physical_electron_count,
            self.total_represented_physical_particle_count,
        ):
            raise ValueError(
                "continuous represented count must equal the declared realized/expected count"
            )
        expected_signed_charge = (
            -abs(ELECTRON_CHARGE_C)
            * self.realized_or_expected_physical_electron_count
        )
        if not _sampling_close(
            expected_signed_charge, self.signed_total_represented_charge_c
        ):
            raise ValueError(
                "continuous represented signed charge must match physical electron weights"
            )
        expected_weight = (
            self.realized_or_expected_physical_electron_count
            / self.computational_particle_count
        )
        if not (
            self.uniform_weight
            and _sampling_close(self.minimum_weight, expected_weight)
            and _sampling_close(self.maximum_weight, expected_weight)
        ):
            raise ValueError("continuous source sampling requires one exact uniform weight")
        if self.statistical_model == "steady_state":
            if self.normalization != "exact_expected_charge_stratified_time_samples":
                raise ValueError("steady-state source normalization contract is inconsistent")
            if self.rng_streams:
                raise ValueError("stratified steady-state source times use no RNG stream")
            if not _sampling_close(
                self.realized_or_expected_physical_electron_count,
                self.expected_physical_electron_count,
            ):
                raise ValueError("steady-state represented count must equal its expectation")
            half_bin_s = self.observation_time_s / (
                2.0 * self.computational_particle_count
            )
            if not (
                _sampling_close(self.minimum_emission_time_s, lower_s + half_bin_s)
                and _sampling_close(
                    self.maximum_emission_time_s, upper_s - half_bin_s
                )
                and _sampling_close(
                    self.mean_emission_time_s,
                    lower_s + 0.5 * self.observation_time_s,
                )
            ):
                raise ValueError("steady-state stratified time summary is inconsistent")
        else:
            if (
                self.normalization
                != "poisson_realized_charge_conditional_uniform_time_samples"
            ):
                raise ValueError("Poisson source normalization contract is inconsistent")
            if self.rng_streams != {"poisson_count": 1, "arrival_time": 2}:
                raise ValueError("Poisson source RNG stream map is inconsistent")
            if not self.realized_or_expected_physical_electron_count.is_integer():
                raise ValueError("Poisson represented physical-electron count must be integral")
        return self


class PulsedSourceSamplingSummary(_SourceSamplingSummaryBase):
    beam_representation: Literal["pulsed_bunch"] = "pulsed_bunch"
    temporal_rng: Literal[_TEMPORAL_RNG_NAME] = _TEMPORAL_RNG_NAME
    rng_streams: dict[str, StrictInt]
    temporal_profile: Literal["gaussian", "uniform"]
    pulse_duration_fwhm_s: _StrictFiniteFloat = Field(gt=0.0)
    declared_pulse_center_time_s: _StrictFiniteFloat
    realized_bunch_timing_jitter_s: _StrictFiniteFloat
    timing_jitter_standard_deviation_s: _StrictFiniteFloat = Field(ge=0.0)
    bunch_charge_magnitude_c: _StrictFiniteFloat = Field(gt=0.0)
    normalization: Literal["exact_declared_bunch_charge"] = (
        "exact_declared_bunch_charge"
    )
    pulse_train_scope: Literal["one_bunch_only"] = "one_bunch_only"
    repetition_rate_hz: _StrictFiniteFloat | None = Field(default=None, gt=0.0)
    temporal_standard_deviation_s: _StrictFiniteFloat | None = Field(
        default=None, gt=0.0
    )
    uniform_support_width_s: _StrictFiniteFloat | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def pulsed_normalization_is_self_consistent(self) -> "PulsedSourceSamplingSummary":
        if self.rng_streams != {"bunch_jitter": 3, "profile_time": 4}:
            raise ValueError("pulsed source RNG stream map is inconsistent")
        if self.timing_jitter_standard_deviation_s == 0.0 and (
            self.realized_bunch_timing_jitter_s != 0.0
        ):
            raise ValueError("zero pulse jitter sigma requires zero realized bunch jitter")
        expected_count = self.bunch_charge_magnitude_c / abs(ELECTRON_CHARGE_C)
        if not _sampling_close(
            expected_count, self.total_represented_physical_particle_count
        ):
            raise ValueError("pulsed represented count must equal Q/|q_e|")
        if not _sampling_close(
            -self.bunch_charge_magnitude_c,
            self.signed_total_represented_charge_c,
        ):
            raise ValueError("pulsed represented signed charge must equal -bunch_charge")
        expected_weight = expected_count / self.computational_particle_count
        if not (
            self.uniform_weight
            and _sampling_close(self.minimum_weight, expected_weight)
            and _sampling_close(self.maximum_weight, expected_weight)
        ):
            raise ValueError("pulsed source sampling requires one exact uniform weight")
        realized_center_s = (
            self.declared_pulse_center_time_s + self.realized_bunch_timing_jitter_s
        )
        if self.temporal_profile == "gaussian":
            expected_sigma_s = self.pulse_duration_fwhm_s / (
                2.0 * math.sqrt(2.0 * math.log(2.0))
            )
            if self.uniform_support_width_s is not None or (
                self.temporal_standard_deviation_s is None
                or not _sampling_close(
                    self.temporal_standard_deviation_s, expected_sigma_s
                )
            ):
                raise ValueError("Gaussian pulse width metadata is inconsistent")
        else:
            if self.temporal_standard_deviation_s is not None or (
                self.uniform_support_width_s is None
                or not _sampling_close(
                    self.uniform_support_width_s, self.pulse_duration_fwhm_s
                )
            ):
                raise ValueError("uniform pulse support metadata is inconsistent")
            lower_s = realized_center_s - 0.5 * self.uniform_support_width_s
            upper_s = realized_center_s + 0.5 * self.uniform_support_width_s
            tolerance_s = 8.0 * max(
                math.ulp(realized_center_s),
                math.ulp(self.uniform_support_width_s),
            )
            if not (
                self.minimum_emission_time_s >= lower_s - tolerance_s
                and self.maximum_emission_time_s < upper_s + tolerance_s
            ):
                raise ValueError("uniform pulse samples lie outside the declared support")
        return self


SourceSamplingSummary = Annotated[
    Union[
        FiniteSourceSamplingSummary,
        ContinuousSourceSamplingSummary,
        PulsedSourceSamplingSummary,
    ],
    Field(discriminator="beam_representation"),
]
_SOURCE_SAMPLING_SUMMARY_ADAPTER = TypeAdapter(SourceSamplingSummary)


class ExplicitParticleSource(StrictModel):
    type: Literal["explicit_particles"] = "explicit_particles"
    particles: list[ParticleState] = Field(min_length=1)
    beam_representation: BeamRepresentation = Field(default_factory=FiniteEnsembleRepresentation)

    @model_validator(mode="after")
    def explicit_particles_require_finite_representation(self) -> "ExplicitParticleSource":
        if not isinstance(self.beam_representation, FiniteEnsembleRepresentation):
            raise ValueError(
                "explicit_particles support only finite_ensemble representation; temporal "
                "current/charge normalization requires a generated source model"
            )
        if (
            self.beam_representation.interpretation == "physical_particles"
            and any(particle.weight != 1.0 for particle in self.particles)
        ):
            raise ValueError(
                "explicit physical_particles require unit weights; select macroparticles "
                "for physical-equivalent multiplicities"
            )
        return self

    def sample(self, seed: int) -> list[ParticleState]:
        return self.sample_with_metadata(seed).particles

    def sample_with_metadata(self, seed: int) -> _SampledSourceBatch:
        sampled = [particle.model_copy(deep=True) for particle in self.particles]
        return _apply_beam_representation(
            sampled,
            self.beam_representation,
            seed=seed,
            current=None,
            source_configuration=self.model_dump(mode="json"),
        )


class MonoenergeticElectronSource(StrictModel):
    type: Literal["monoenergetic_electron"] = "monoenergetic_electron"
    kinetic_energy: Energy
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    position: tuple[Length, Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    )
    emission_time: Time = Field(default_factory=lambda: 0.0 * u.s)
    particle_count: int = Field(default=1, ge=1)
    current: ElectricCurrent | None = None
    beam_representation: BeamRepresentation = Field(default_factory=FiniteEnsembleRepresentation)

    @field_validator("direction")
    @classmethod
    def direction_must_be_valid(cls, value: tuple[float, float, float]):
        _normalised(value)
        return value

    @field_validator("kinetic_energy")
    @classmethod
    def energy_must_be_nonnegative(cls, value):
        if si_value(value, "joule") < 0.0:
            raise ValueError("kinetic energy cannot be negative")
        return value

    @field_validator("current")
    @classmethod
    def current_must_be_nonnegative(cls, value):
        if value is not None and si_value(value, "ampere") < 0.0:
            raise ValueError("source current is a positive conventional-current magnitude")
        return value

    @model_validator(mode="after")
    def representation_count_and_current_are_unambiguous(
        self,
    ) -> "MonoenergeticElectronSource":
        representation = self.beam_representation
        if isinstance(representation, (ContinuousBeamRepresentation, PulsedBunchRepresentation)):
            if representation.representative_particle_count != self.particle_count:
                raise ValueError(
                    "particle_count must equal beam_representation.representative_particle_count"
                )
        if isinstance(representation, ContinuousBeamRepresentation):
            if self.current is None or si_value(self.current, "ampere") <= 0.0:
                raise ValueError("continuous-beam sampling requires a positive source current")
        if isinstance(representation, PulsedBunchRepresentation) and self.current is not None:
            raise ValueError(
                "pulsed-bunch normalization uses bunch_charge; source current would be ambiguous"
            )
        return self

    def _energies_joule(self, seed: int) -> np.ndarray:
        del seed
        return np.full(self.particle_count, si_value(self.kinetic_energy, "joule"))

    def _sample_finite(self, seed: int) -> list[ParticleState]:
        direction = _normalised(self.direction)
        particles: list[ParticleState] = []
        for index, energy_j in enumerate(self._energies_joule(seed)):
            magnitude = momentum_magnitude_from_kinetic_energy(float(energy_j), ELECTRON_MASS_KG)
            momentum = direction * magnitude
            particles.append(
                ParticleState(
                    position=self.position,
                    momentum=tuple(component * u.kg * u.m / u.s for component in momentum),
                    time=self.emission_time,
                    charge=ELECTRON_CHARGE_C * u.C,
                    mass=ELECTRON_MASS_KG * u.kg,
                    source_sample_id=index,
                )
            )
        return particles

    def sample_with_metadata(self, seed: int) -> _SampledSourceBatch:
        return _apply_beam_representation(
            self._sample_finite(seed),
            self.beam_representation,
            seed=seed,
            current=self.current,
            source_configuration=self.model_dump(mode="json"),
        )

    def sample(self, seed: int) -> list[ParticleState]:
        return self.sample_with_metadata(seed).particles


class ColdFEG(MonoenergeticElectronSource):
    type: Literal["cold_feg"] = "cold_feg"
    energy_spread_fwhm: Energy | None = None
    virtual_source_size: Length | None = None
    angular_spread_rms: Angle | None = None
    virtual_source_size_definition: Literal["rms_per_axis", "fwhm_per_axis"] | None = None
    position_angle_correlation_x: float = Field(default=0.0, ge=-1.0, le=1.0)
    position_angle_correlation_y: float = Field(default=0.0, ge=-1.0, le=1.0)
    rng_algorithm: Literal["numpy_pcg64dxsm"] = "numpy_pcg64dxsm"
    transverse_distribution: Literal[
        "point_source", "gaussian", "uniform_disk", "user_distribution"
    ] = "point_source"
    emission_model: Literal[
        "energy_only", "gaussian_6d", "measured_distribution", "user_distribution"
    ] = "energy_only"
    parameter_provenance: str = Field(
        default="user-supplied generic cold-FEG parameters; not serial-specific calibration",
        min_length=1,
    )

    @field_validator("energy_spread_fwhm")
    @classmethod
    def spread_must_be_nonnegative(cls, value):
        if value is not None and si_value(value, "joule") < 0.0:
            raise ValueError("energy-spread FWHM cannot be negative")
        return value

    @field_validator("virtual_source_size", "angular_spread_rms")
    @classmethod
    def optional_widths_are_nonnegative(cls, value):
        if value is not None and float(value.to_base_units().magnitude) < 0.0:
            raise ValueError("source widths cannot be negative")
        return value

    @model_validator(mode="after")
    def executable_gaussian_model_is_unambiguous(self) -> "ColdFEG":
        if self.virtual_source_size is not None and self.virtual_source_size_definition is None:
            raise ValueError(
                "virtual_source_size requires explicit virtual_source_size_definition"
            )
        if self.emission_model == "gaussian_6d":
            if self.transverse_distribution != "gaussian":
                raise ValueError("gaussian_6d emission requires transverse_distribution='gaussian'")
            if self.virtual_source_size is None or si_value(self.virtual_source_size, "meter") <= 0.0:
                raise ValueError("gaussian_6d emission requires positive virtual_source_size")
            if self.angular_spread_rms is None or si_value(self.angular_spread_rms, "radian") <= 0.0:
                raise ValueError("gaussian_6d emission requires positive angular_spread_rms")
        return self

    @staticmethod
    def _generator(seed: int) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64DXSM(seed))

    def _energy_sigma_joule(self) -> float:
        if self.energy_spread_fwhm is None:
            return 0.0
        return si_value(self.energy_spread_fwhm, "joule") / (
            2.0 * math.sqrt(2.0 * math.log(2.0))
        )

    def _energies_joule(self, seed: int) -> np.ndarray:
        mean = si_value(self.kinetic_energy, "joule")
        if self.energy_spread_fwhm is None or self.particle_count == 1:
            return np.full(self.particle_count, mean)
        energies = self._generator(seed).normal(mean, self._energy_sigma_joule(), self.particle_count)
        if np.any(energies < 0.0):
            raise ValueError("sampled a negative kinetic energy; source distribution is outside validity")
        return energies

    @staticmethod
    def _transverse_basis(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        candidate = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(candidate, direction))) > 0.9:
            candidate = np.array([0.0, 1.0, 0.0])
        first = candidate - np.dot(candidate, direction) * direction
        first /= np.linalg.norm(first)
        second = np.cross(direction, first)
        return first, second

    def _transverse_sigma_m(self) -> float:
        assert self.virtual_source_size is not None
        size = si_value(self.virtual_source_size, "meter")
        if self.virtual_source_size_definition == "rms_per_axis":
            return size
        if self.virtual_source_size_definition == "fwhm_per_axis":
            return size / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        raise ValueError("virtual source size definition is required")

    def _sample_finite(self, seed: int) -> list[ParticleState]:
        if self.emission_model != "gaussian_6d":
            return super()._sample_finite(seed)

        generator = self._generator(seed)
        mean_energy = si_value(self.kinetic_energy, "joule")
        energy_sigma = self._energy_sigma_joule()
        energies = (
            generator.normal(mean_energy, energy_sigma, self.particle_count)
            if energy_sigma > 0.0
            else np.full(self.particle_count, mean_energy)
        )
        if np.any(energies < 0.0):
            raise ValueError("sampled a negative kinetic energy; source distribution is outside validity")

        position_sigma = self._transverse_sigma_m()
        assert self.angular_spread_rms is not None
        angle_sigma = si_value(self.angular_spread_rms, "radian")

        def correlated_pair(correlation: float) -> tuple[np.ndarray, np.ndarray]:
            independent = generator.normal(size=(self.particle_count, 2))
            position_offsets = position_sigma * independent[:, 0]
            angle_offsets = angle_sigma * (
                correlation * independent[:, 0]
                + math.sqrt(max(0.0, 1.0 - correlation * correlation)) * independent[:, 1]
            )
            return position_offsets, angle_offsets

        x_local, theta_x = correlated_pair(self.position_angle_correlation_x)
        y_local, theta_y = correlated_pair(self.position_angle_correlation_y)
        axis = _normalised(self.direction)
        transverse_x, transverse_y = self._transverse_basis(axis)
        center = np.asarray([si_value(value, "meter") for value in self.position])
        particles: list[ParticleState] = []
        for index in range(self.particle_count):
            position = center + x_local[index] * transverse_x + y_local[index] * transverse_y
            direction = axis + theta_x[index] * transverse_x + theta_y[index] * transverse_y
            direction /= np.linalg.norm(direction)
            magnitude = momentum_magnitude_from_kinetic_energy(
                float(energies[index]), ELECTRON_MASS_KG
            )
            momentum = magnitude * direction
            particles.append(
                ParticleState(
                    position=tuple(component * u.m for component in position),
                    momentum=tuple(component * u.kg * u.m / u.s for component in momentum),
                    time=self.emission_time,
                    charge=ELECTRON_CHARGE_C * u.C,
                    mass=ELECTRON_MASS_KG * u.kg,
                    source_sample_id=index,
                )
            )
        return particles


def _temporal_generator(seed: int, stream_name: str) -> np.random.Generator:
    stream_id = _TEMPORAL_RNG_STREAMS[stream_name]
    entropy = [seed & 0xFFFF_FFFF, seed >> 32]
    seed_sequence = np.random.SeedSequence(
        entropy,
        spawn_key=(_TEMPORAL_RNG_CONTRACT_VERSION, stream_id),
    )
    return np.random.Generator(np.random.PCG64DXSM(seed_sequence))


def _source_sample_manifest_sha256_si(
    identifiers,
    times_s,
    weights,
    positions_m,
    momenta_kg_m_s,
    charges_c,
    masses_kg,
) -> str:
    arrays = (
        np.asarray(identifiers, dtype="<u8"),
        np.asarray(times_s, dtype="<f8"),
        np.asarray(weights, dtype="<f8"),
        np.asarray(positions_m, dtype="<f8"),
        np.asarray(momenta_kg_m_s, dtype="<f8"),
        np.asarray(charges_c, dtype="<f8"),
        np.asarray(masses_kg, dtype="<f8"),
    )
    digest = hashlib.sha256(b"tembeam.source_sampling_manifest.v1\0")
    for array in arrays:
        digest.update(np.asarray(array.shape, dtype="<u8").tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _sample_manifest_sha256(particles: list[ParticleState]) -> str:
    identifiers = [particle.source_sample_id for particle in particles]
    times = [si_value(particle.time, "second") for particle in particles]
    weights = [particle.weight for particle in particles]
    positions = [
        [si_value(value, "meter") for value in particle.position]
        for particle in particles
    ]
    momenta = [
        [si_value(value, "kilogram * meter / second") for value in particle.momentum]
        for particle in particles
    ]
    charges = [si_value(particle.charge, "coulomb") for particle in particles]
    masses = [si_value(particle.mass, "kilogram") for particle in particles]
    return _source_sample_manifest_sha256_si(
        identifiers,
        times,
        weights,
        positions,
        momenta,
        charges,
        masses,
    )


def _sampling_descriptor(
    particles: list[ParticleState],
    representation: BeamRepresentation,
    *,
    seed: int,
    source_configuration: dict[str, Any],
    temporal: dict[str, Any],
) -> dict[str, Any]:
    times = np.asarray(
        [si_value(particle.time, "second") for particle in particles], dtype=np.float64
    )
    weights = np.asarray([particle.weight for particle in particles], dtype=np.float64)
    charges = np.asarray(
        [si_value(particle.charge, "coulomb") for particle in particles],
        dtype=np.float64,
    )
    payload = {
        "descriptor_version": "tembeam.source_sampling.v1",
        "beam_representation": representation.type,
        "computational_particle_count": len(particles),
        "source_sample_ids_unique": len({item.source_sample_id for item in particles})
        == len(particles),
        "weight_convention": "positive_number_of_represented_physical_particles",
        "total_represented_physical_particle_count": float(math.fsum(weights)),
        "signed_total_represented_charge_c": float(math.fsum(weights * charges)),
        "uniform_weight": bool(np.all(weights == weights[0])),
        "minimum_weight": float(np.min(weights)),
        "maximum_weight": float(np.max(weights)),
        "minimum_emission_time_s": float(np.min(times)),
        "maximum_emission_time_s": float(np.max(times)),
        "mean_emission_time_s": float(np.mean(times)),
        "temporal_rng": _TEMPORAL_RNG_NAME,
        "numpy_version": np.__version__,
        "root_random_seed": seed,
        "sample_manifest_sha256": _sample_manifest_sha256(particles),
        "sample_manifest_contract": _SOURCE_SAMPLE_MANIFEST_CONTRACT,
        "source_configuration_sha256": _source_configuration_sha256(
            source_configuration
        ),
        "source_configuration_contract": _SOURCE_CONFIGURATION_CONTRACT,
        "descriptor_payload_contract": _DESCRIPTOR_PAYLOAD_CONTRACT,
        **temporal,
    }
    normalized_payload = _SOURCE_SAMPLING_SUMMARY_ADAPTER.validate_python(
        payload
    ).model_dump(mode="json")
    normalized_payload["descriptor_payload_sha256"] = _descriptor_payload_sha256(
        normalized_payload
    )
    return _SOURCE_SAMPLING_SUMMARY_ADAPTER.validate_python(
        normalized_payload
    ).model_dump(mode="json")


def _apply_beam_representation(
    particles: list[ParticleState],
    representation: BeamRepresentation,
    *,
    seed: int,
    current: ElectricCurrent | None,
    source_configuration: dict[str, Any],
) -> _SampledSourceBatch:
    if not particles:
        raise ValueError("source sampling produced an empty computational ensemble")
    identifiers = [particle.source_sample_id for particle in particles]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("source sampling requires unique source_sample_id values")

    if isinstance(representation, FiniteEnsembleRepresentation):
        descriptor = _sampling_descriptor(
            particles,
            representation,
            seed=seed,
            source_configuration=source_configuration,
            temporal={
                "interpretation": representation.interpretation,
                "temporal_sampling": "source_declared_particle_times",
                "normalization": "declared_particle_weights",
                "temporal_rng": None,
                "rng_streams": {},
            },
        )
        return _SampledSourceBatch(particles, descriptor)

    if len(particles) != representation.representative_particle_count:
        raise ValueError(
            "sampled particle count must equal representative_particle_count"
        )
    initial_times = np.asarray(
        [si_value(particle.time, "second") for particle in particles], dtype=np.float64
    )
    if not np.all(initial_times == initial_times[0]):
        raise ValueError(
            "continuous and pulsed temporal sampling require one common source emission-time anchor"
        )
    anchor_s = float(initial_times[0])
    count = len(particles)
    if isinstance(representation, ContinuousBeamRepresentation):
        if current is None:
            raise ValueError("continuous-beam sampling requires a declared source current")
        current_a = si_value(current, "ampere")
        if current_a <= 0.0:
            raise ValueError("continuous-beam source current must be positive")
        duration_s = si_value(representation.observation_time, "second")
        window_upper_s = anchor_s + duration_s
        if not np.isfinite(window_upper_s) or window_upper_s <= anchor_s:
            raise ValueError(
                "continuous observation window is not representable at the emission-time anchor"
            )
        expected_physical_count = current_a * duration_s / abs(ELECTRON_CHARGE_C)
        if not np.isfinite(expected_physical_count) or expected_physical_count <= 0.0:
            raise ValueError("continuous-beam expected physical electron count is not finite positive")
        if representation.statistical_model == "steady_state":
            offsets_s = (np.arange(count, dtype=np.float64) + 0.5) * duration_s / count
            represented_count = expected_physical_count
            normalization = "exact_expected_charge_stratified_time_samples"
        elif representation.statistical_model == "poisson_arrivals":
            count_generator = _temporal_generator(seed, "continuous_poisson_count")
            try:
                represented_count = float(count_generator.poisson(expected_physical_count))
            except ValueError as exc:
                raise ValueError(
                    "continuous-beam Poisson expectation exceeds the executable RNG range"
                ) from exc
            if represented_count <= 0.0:
                raise ValueError(
                    "Poisson arrival realization contained zero physical electrons; "
                    "increase current or observation_time"
                )
            arrival_generator = _temporal_generator(seed, "continuous_arrival_time")
            offsets_s = arrival_generator.uniform(0.0, duration_s, count)
            normalization = "poisson_realized_charge_conditional_uniform_time_samples"
        else:
            raise ValueError(
                "continuous-beam user_distribution sampling is not implemented"
            )
        emission_times_s = anchor_s + offsets_s
        weight = represented_count / count
        temporal = {
            "statistical_model": representation.statistical_model,
            "observation_time_s": duration_s,
            "emission_window_half_open_s": [anchor_s, window_upper_s],
            "conventional_current_magnitude_a": current_a,
            "expected_physical_electron_count": expected_physical_count,
            "realized_or_expected_physical_electron_count": represented_count,
            "normalization": normalization,
            "arrival_process_scope": "one_declared_observation_window",
            "rng_streams": (
                {}
                if representation.statistical_model == "steady_state"
                else {
                    "poisson_count": _TEMPORAL_RNG_STREAMS[
                        "continuous_poisson_count"
                    ],
                    "arrival_time": _TEMPORAL_RNG_STREAMS[
                        "continuous_arrival_time"
                    ],
                }
            ),
        }
    elif isinstance(representation, PulsedBunchRepresentation):
        bunch_charge_c = si_value(representation.bunch_charge, "coulomb")
        represented_count = bunch_charge_c / abs(ELECTRON_CHARGE_C)
        width_s = si_value(representation.pulse_duration_fwhm, "second")
        jitter_sigma_s = (
            0.0
            if representation.timing_jitter_rms is None
            else si_value(representation.timing_jitter_rms, "second")
        )
        jitter_generator = _temporal_generator(seed, "pulse_bunch_jitter")
        profile_generator = _temporal_generator(seed, "pulse_profile_time")
        bunch_jitter_s = (
            float(jitter_generator.normal(0.0, jitter_sigma_s))
            if jitter_sigma_s > 0.0
            else 0.0
        )
        realized_center_s = anchor_s + bunch_jitter_s
        if not np.isfinite(realized_center_s) or (
            realized_center_s - 0.5 * width_s == realized_center_s
            and realized_center_s + 0.5 * width_s == realized_center_s
        ):
            raise ValueError(
                "pulse duration is not representable at the realized coordinate-time center"
            )
        if representation.temporal_profile == "gaussian":
            sigma_s = width_s / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            offsets_s = profile_generator.normal(0.0, sigma_s, count)
            profile_parameter = {"temporal_standard_deviation_s": sigma_s}
        elif representation.temporal_profile == "uniform":
            offsets_s = profile_generator.uniform(-0.5 * width_s, 0.5 * width_s, count)
            profile_parameter = {"uniform_support_width_s": width_s}
        else:
            raise ValueError("pulsed-bunch tabulated temporal sampling is not implemented")
        emission_times_s = anchor_s + bunch_jitter_s + offsets_s
        weight = represented_count / count
        temporal = {
            "temporal_profile": representation.temporal_profile,
            "pulse_duration_fwhm_s": width_s,
            "declared_pulse_center_time_s": anchor_s,
            "realized_bunch_timing_jitter_s": bunch_jitter_s,
            "timing_jitter_standard_deviation_s": jitter_sigma_s,
            "bunch_charge_magnitude_c": bunch_charge_c,
            "normalization": "exact_declared_bunch_charge",
            "pulse_train_scope": "one_bunch_only",
            "repetition_rate_hz": (
                None
                if representation.repetition_rate is None
                else si_value(representation.repetition_rate, "hertz")
            ),
            "rng_streams": {
                "bunch_jitter": _TEMPORAL_RNG_STREAMS["pulse_bunch_jitter"],
                "profile_time": _TEMPORAL_RNG_STREAMS["pulse_profile_time"],
            },
            **profile_parameter,
        }
    else:  # pragma: no cover - discriminated union exhaustiveness guard
        raise TypeError(f"unsupported beam representation {type(representation).__name__}")

    if not np.all(np.isfinite(emission_times_s)) or not np.isfinite(weight) or weight <= 0.0:
        raise ValueError("temporal source sampling produced non-finite times or weights")
    for particle, emission_time_s in zip(particles, emission_times_s, strict=True):
        particle.time = float(emission_time_s) * u.s
        particle.weight = float(weight)
    descriptor = _sampling_descriptor(
        particles,
        representation,
        seed=seed,
        source_configuration=source_configuration,
        temporal=temporal,
    )
    return _SampledSourceBatch(particles, descriptor)


ParticleSource = Annotated[
    Union[ExplicitParticleSource, MonoenergeticElectronSource, ColdFEG],
    Field(discriminator="type"),
]
