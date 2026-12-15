"""Declarative physical-component contracts for canonical TEM scenes.

Components reference named entries in ``Simulation.fields``.  They never copy
field-map or scripted-field payloads into the component tree, which keeps one
authoritative field declaration across Python, JSON, and future GUI editors.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal, Union

import numpy as np
from pydantic import Field, field_validator, model_validator

from .base import StrictModel
from .response_models import STATIC_DIPOLE_STRENGTH_CALIBRATION_APPROXIMATION
from .units import Angle, Length, si_value, u
from .waveforms import Constant, QuantityValue, Waveform, require_waveform_dimension


EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION = (
    "effective_prescribed_field_no_drive_response_scaling"
)


class RigidTransform(StrictModel):
    position: tuple[Length, Length, Length] = Field(
        default_factory=lambda: (0.0 * u.m, 0.0 * u.m, 0.0 * u.m)
    )
    orientation_quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @field_validator("orientation_quaternion_xyzw")
    @classmethod
    def orientation_is_a_unit_quaternion(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        if not all(math.isfinite(component) for component in value):
            raise ValueError("orientation quaternion must be finite")
        norm = math.sqrt(sum(component * component for component in value))
        if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("orientation quaternion must have unit norm")
        return value

    def rotation_matrix_local_to_global(self) -> np.ndarray:
        """Return the active right-handed local-to-global rotation matrix."""

        x, y, z, w = self.orientation_quaternion_xyzw
        return np.asarray(
            (
                (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
                (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
                (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
            ),
            dtype=np.float64,
        )

    def translation_global_m(self) -> np.ndarray:
        return np.asarray([si_value(value, "meter") for value in self.position], dtype=np.float64)

    @staticmethod
    def _finite_vector(value, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be a finite three-vector")
        return vector

    def local_to_global_point_si(self, local_position_m) -> np.ndarray:
        local = self._finite_vector(local_position_m, "local_position_m")
        return self.rotation_matrix_local_to_global() @ local + self.translation_global_m()

    def global_to_local_point_si(self, global_position_m) -> np.ndarray:
        global_position = self._finite_vector(global_position_m, "global_position_m")
        return self.rotation_matrix_local_to_global().T @ (
            global_position - self.translation_global_m()
        )

    def local_to_global_vector_si(self, local_vector) -> np.ndarray:
        local = self._finite_vector(local_vector, "local_vector")
        return self.rotation_matrix_local_to_global() @ local

    def global_to_local_vector_si(self, global_vector) -> np.ndarray:
        global_value = self._finite_vector(global_vector, "global_vector")
        return self.rotation_matrix_local_to_global().T @ global_value


class MaterialDeclaration(StrictModel):
    name: str = Field(min_length=1)
    identifier: str | None = Field(default=None, min_length=1)
    source: str = Field(min_length=1)


class ValidityDeclaration(StrictModel):
    statement: str = Field(min_length=1)
    minimum_fidelity: Literal["F0", "F1", "F2", "F3", "F4"] = "F0"
    calibrated: bool = False


class ParameterProvenance(StrictModel):
    source_class: Literal[
        "generic", "public", "restricted", "user_supplied", "estimated", "fitted"
    ] = "generic"
    source: str = Field(default="unvalidated generic declaration", min_length=1)
    citation: str | None = Field(default=None, min_length=1)
    calibration_identifier: str | None = Field(default=None, min_length=1)
    confidence: Literal["unknown", "low", "medium", "high"] = "unknown"


class GuiRepresentation(StrictModel):
    category: str = Field(min_length=1)
    icon: str | None = Field(default=None, min_length=1)
    color: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")


class ControlChannel(StrictModel):
    name: str = Field(min_length=1)
    physical_quantity: Literal[
        "voltage", "current", "electric_field", "magnetic_field", "dimensionless"
    ]
    waveform: Waveform

    @model_validator(mode="after")
    def waveform_has_channel_dimension(self) -> "ControlChannel":
        expected = {
            "voltage": "volt",
            "current": "ampere",
            "electric_field": "volt / meter",
            "magnetic_field": "tesla",
            "dimensionless": "dimensionless",
        }[self.physical_quantity]
        require_waveform_dimension(self.waveform, expected, self.name)
        return self


class EffectivePrescribedFieldBinding(StrictModel):
    """Bind a field that is already effective at one exact constant drive.

    This is deliberately not a transfer function.  The referenced field is
    used as declared only when the component's named drive equals
    ``reference_drive``; no drive scaling, interpolation, or extrapolation
    is implied.
    """

    mode: Literal["effective_prescribed_field_at_constant_drive"] = (
        "effective_prescribed_field_at_constant_drive"
    )
    field_reference: str = Field(min_length=1)
    field_coordinate_frame: Literal["global"] = "global"
    drive_name: Literal["current", "voltage"] = "current"
    reference_drive: QuantityValue
    response_semantics: Literal[
        "field_is_effective_only_at_reference_drive_no_scaling_or_interpolation"
    ] = "field_is_effective_only_at_reference_drive_no_scaling_or_interpolation"

    @model_validator(mode="after")
    def reference_drive_matches_named_drive_dimension(
        self,
    ) -> "EffectivePrescribedFieldBinding":
        expected_unit = self.reference_drive_unit_si
        try:
            self.reference_drive.quantity().to(expected_unit)
        except Exception as exc:
            raise ValueError(
                f"effective prescribed field {self.drive_name} reference_drive must be "
                f"compatible with {expected_unit}"
            ) from exc
        return self

    @property
    def reference_drive_unit_si(self) -> Literal["ampere", "volt"]:
        """Canonical SI unit implied by :attr:`drive_name`."""

        return "ampere" if self.drive_name == "current" else "volt"

    @property
    def reference_drive_value_si(self) -> float:
        """Reference-drive magnitude in its canonical SI unit."""

        return float(
            self.reference_drive.quantity().to(self.reference_drive_unit_si).magnitude
        )


class PhysicalComponent(StrictModel):
    """Metadata common to every physical field-producing/modifying object."""

    name: str = Field(min_length=1)
    model_version: str = Field(default="1.0", min_length=1)
    enabled: bool = True
    local_frame: str = Field(default="component_local_cartesian_xyz", min_length=1)
    transform: RigidTransform = Field(default_factory=RigidTransform)
    field_references: list[str] = Field(default_factory=list)
    controls: list[ControlChannel] = Field(default_factory=list)
    materials: list[MaterialDeclaration] = Field(default_factory=list)
    validity: ValidityDeclaration = Field(
        default_factory=lambda: ValidityDeclaration(
            statement="declarative only until component validation is supplied"
        )
    )
    symmetry: list[Literal["none", "axial", "mirror_x", "mirror_y", "periodic"]] = Field(
        default_factory=lambda: ["none"]
    )
    provenance: ParameterProvenance = Field(default_factory=ParameterProvenance)
    supported_fidelity: list[Literal["F0", "F1", "F2", "F3", "F4"]] = Field(
        default_factory=lambda: ["F0"]
    )
    approximation_flags: list[str] = Field(default_factory=list)
    response_map_reference: str | None = Field(default=None, min_length=1)
    gui: GuiRepresentation

    @field_validator("field_references", "approximation_flags")
    @classmethod
    def strings_are_unique(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("references and approximation flags cannot be empty")
        if len(value) != len(set(value)):
            raise ValueError("references and approximation flags must be unique")
        return value

    @field_validator("controls")
    @classmethod
    def control_channel_names_are_unambiguous(
        cls, value: list[ControlChannel]
    ) -> list[ControlChannel]:
        normalized = [control.name.strip().casefold() for control in value]
        if len(normalized) != len(set(normalized)):
            raise ValueError("generic control-channel names must be unique ignoring case and whitespace")
        return value

    def _reject_concrete_drive_control(self, field_name: str) -> None:
        """Reserve a concrete drive field name against generic-control duplication."""

        reserved = field_name.casefold()
        if any(control.name.strip().casefold() == reserved for control in self.controls):
            raise ValueError(
                f"generic control channel {field_name!r} conflicts with concrete drive field "
                f"{field_name!r}; use the concrete field or a distinctly named auxiliary channel"
            )

    def _validate_effective_prescribed_field_binding(
        self,
        *,
        binding: EffectivePrescribedFieldBinding | None,
        drive: Waveform,
        drive_name: Literal["current", "voltage"],
        component_label: str,
    ) -> None:
        """Validate an exact, unscaled prescribed-field operating point.

        A missing binding leaves legacy/declaration-only component models valid.
        When a binding is present, the component becomes executable only at the
        one declared constant drive.  This validation deliberately defines no
        response curve, interpolation, extrapolation, or unitless scale factor.
        """

        if binding is None:
            return
        expected_unit = "ampere" if drive_name == "current" else "volt"
        if binding.drive_name != drive_name:
            raise ValueError(
                f"{component_label} effective field binding drive_name must be "
                f"{drive_name!r}"
            )
        if binding.field_reference not in self.field_references:
            raise ValueError(
                "effective field binding must name an existing field_reference"
            )
        if self.field_references != [binding.field_reference]:
            raise ValueError(
                f"effective {component_label} binding requires exactly one matching "
                "field_reference"
            )
        if not isinstance(drive, Constant):
            raise ValueError(
                f"effective prescribed field binding requires a Constant {drive_name} waveform"
            )
        require_waveform_dimension(
            drive, expected_unit, f"effective prescribed field {drive_name}"
        )
        try:
            drive_si = float(drive.value.quantity().to(expected_unit).magnitude)
            reference_si = binding.reference_drive_value_si
        except Exception as exc:
            raise ValueError(
                f"effective prescribed field {drive_name} and reference_drive must be "
                f"compatible with {expected_unit}"
            ) from exc
        if not math.isclose(drive_si, reference_si, rel_tol=1.0e-12, abs_tol=0.0):
            raise ValueError(
                f"Constant {drive_name} must equal the effective field binding "
                "reference_drive"
            )
        if EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION not in self.approximation_flags:
            raise ValueError(
                "effective prescribed field binding requires approximation flag "
                f"{EFFECTIVE_PRESCRIBED_FIELD_APPROXIMATION!r}"
            )
        if self.provenance.source_class == "generic":
            raise ValueError(
                "effective prescribed field binding requires explicit non-generic "
                "parameter provenance"
            )
        if self.validity.calibrated and self.provenance.calibration_identifier is None:
            raise ValueError(
                "a calibrated effective prescribed field requires a calibration_identifier"
            )


class MagneticRoundLens(PhysicalComponent):
    type: Literal["magnetic_round_lens"] = "magnetic_round_lens"
    effective_length: Length
    bore_radius: Length
    current: Waveform
    effective_field_binding: EffectivePrescribedFieldBinding | None = None
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="magnetic_lens")
    )
    symmetry: list[Literal["none", "axial", "mirror_x", "mirror_y", "periodic"]] = Field(
        default_factory=lambda: ["axial"]
    )

    @model_validator(mode="after")
    def lens_dimensions_are_valid(self) -> "MagneticRoundLens":
        if si_value(self.effective_length, "meter") <= 0.0 or si_value(self.bore_radius, "meter") <= 0.0:
            raise ValueError("magnetic lens length and bore radius must be positive")
        require_waveform_dimension(self.current, "ampere", "magnetic lens current")
        self._reject_concrete_drive_control("current")
        self._validate_effective_prescribed_field_binding(
            binding=self.effective_field_binding,
            drive=self.current,
            drive_name="current",
            component_label="magnetic-lens",
        )
        return self


class ElectrostaticLens(PhysicalComponent):
    type: Literal["electrostatic_lens"] = "electrostatic_lens"
    effective_length: Length
    bore_radius: Length
    voltage: Waveform
    effective_field_binding: EffectivePrescribedFieldBinding | None = None
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="electrostatic_lens")
    )
    symmetry: list[Literal["none", "axial", "mirror_x", "mirror_y", "periodic"]] = Field(
        default_factory=lambda: ["axial"]
    )

    @model_validator(mode="after")
    def lens_dimensions_are_valid(self) -> "ElectrostaticLens":
        if si_value(self.effective_length, "meter") <= 0.0 or si_value(self.bore_radius, "meter") <= 0.0:
            raise ValueError("electrostatic lens length and bore radius must be positive")
        require_waveform_dimension(self.voltage, "volt", "electrostatic lens voltage")
        self._reject_concrete_drive_control("voltage")
        self._validate_effective_prescribed_field_binding(
            binding=self.effective_field_binding,
            drive=self.voltage,
            drive_name="voltage",
            component_label="electrostatic-lens",
        )
        return self


class ElectrostaticAccelerator(PhysicalComponent):
    """Finite accelerating-gap declaration at one exact voltage field point.

    The transformed local positive ``axis_local`` direction points from the
    upstream electrode to the downstream electrode.  With the required voltage
    convention, a positive voltage accelerates an electron travelling along
    that positive axis and increases its kinetic energy by ``e * voltage`` in
    the ideal static-gap limit.

    ``gap_length`` and ``bore_radius`` describe component geometry only.  The
    component transform and ``axis_local`` do not transform a prescribed field
    whose binding explicitly declares the global frame; an executable compiler
    must prove that the referenced field has compatible global placement and
    orientation.
    """

    type: Literal["electrostatic_accelerator"] = "electrostatic_accelerator"
    gap_length: Length
    bore_radius: Length
    axis_local: Literal["x", "y", "z"] = "z"
    voltage_semantics: Literal["downstream_minus_upstream_electrode_potential"]
    voltage: Waveform
    effective_field_binding: EffectivePrescribedFieldBinding | None = None
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="electrostatic_accelerator")
    )
    symmetry: list[Literal["none", "axial", "mirror_x", "mirror_y", "periodic"]] = Field(
        default_factory=lambda: ["axial"]
    )

    @model_validator(mode="after")
    def accelerator_contract_is_valid(self) -> "ElectrostaticAccelerator":
        if (
            si_value(self.gap_length, "meter") <= 0.0
            or si_value(self.bore_radius, "meter") <= 0.0
        ):
            raise ValueError("electrostatic accelerator gap length and bore radius must be positive")
        require_waveform_dimension(
            self.voltage, "volt", "electrostatic accelerator voltage"
        )
        self._reject_concrete_drive_control("voltage")
        self._validate_effective_prescribed_field_binding(
            binding=self.effective_field_binding,
            drive=self.voltage,
            drive_name="voltage",
            component_label="electrostatic-accelerator",
        )
        return self


class Biprism(PhysicalComponent):
    """Wire component metadata bound to an already-global effective field.

    The component transform does not move or rotate the prescribed field.  An
    executable compiler must separately prove that ``wire_axis``, wire geometry,
    and the referenced field declaration describe the same global geometry.
    ``wire_length`` does not add end fields or finite axial support to an ideal
    infinite-wire analytical field.
    """

    type: Literal["biprism"] = "biprism"
    wire_radius: Length
    wire_length: Length
    wire_axis: Literal["x", "y"] = "y"
    voltage: Waveform
    effective_field_binding: EffectivePrescribedFieldBinding | None = None
    gui: GuiRepresentation = Field(default_factory=lambda: GuiRepresentation(category="biprism"))

    @model_validator(mode="after")
    def biprism_is_valid(self) -> "Biprism":
        if si_value(self.wire_radius, "meter") <= 0.0 or si_value(self.wire_length, "meter") <= 0.0:
            raise ValueError("biprism wire radius and length must be positive")
        require_waveform_dimension(self.voltage, "volt", "biprism voltage")
        self._reject_concrete_drive_control("voltage")
        self._validate_effective_prescribed_field_binding(
            binding=self.effective_field_binding,
            drive=self.voltage,
            drive_name="voltage",
            component_label="biprism",
        )
        return self


class MultipoleElement(PhysicalComponent):
    """Idealized magnetic multipole at one exact constant-current field point.

    ``effective_length`` is declared physical/effective geometry, not support
    and not an instruction to truncate a z-invariant analytical field.  The
    current ideal multipole remains nonzero throughout its accepted validity
    domain; true finite support requires a separately validated field envelope
    and runtime implementation.  The component transform likewise does not
    transform an effective field whose binding explicitly declares the global
    frame.
    """

    type: Literal["multipole_element"] = "multipole_element"
    order: int = Field(ge=1, strict=True)
    effective_length: Length
    bore_radius: Length
    axial_model: Literal["z_invariant_over_declared_validity_domain"]
    current: Waveform
    effective_field_binding: EffectivePrescribedFieldBinding | None = None
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="multipole")
    )

    @model_validator(mode="after")
    def multipole_contract_is_valid(self) -> "MultipoleElement":
        if (
            si_value(self.effective_length, "meter") <= 0.0
            or si_value(self.bore_radius, "meter") <= 0.0
        ):
            raise ValueError("multipole effective length and bore radius must be positive")
        require_waveform_dimension(self.current, "ampere", "multipole current")
        self._reject_concrete_drive_control("current")
        self._validate_effective_prescribed_field_binding(
            binding=self.effective_field_binding,
            drive=self.current,
            drive_name="current",
            component_label="multipole",
        )
        return self


class MagneticDeflector(PhysicalComponent):
    """Magnetic deflector bound to a z-invariant effective field declaration.

    The required field convention fixes the pole-frame sign: at zero pole-frame
    angle, local ``+B_y`` bends an electron travelling local ``+z`` toward local
    ``+x``.  This follows the electron's negative charge and the Lorentz-force
    convention used by the runtime.

    ``effective_length`` is declared geometry rather than a hard-edge support
    instruction.  The current analytical slice requires the field to be
    z-invariant throughout its separately declared validity domain; a finite
    fringe-field envelope requires a different validated field model.
    """

    type: Literal["magnetic_deflector"] = "magnetic_deflector"
    effective_length: Length
    bore_radius: Length
    axial_model: Literal["z_invariant_over_declared_validity_domain"]
    field_convention: Literal[
        "at_zero_pole_frame_angle_B_local_plus_y_bends_plus_x_electron_travelling_plus_z"
    ]
    current: Waveform
    effective_field_binding: EffectivePrescribedFieldBinding | None = None
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="magnetic_deflector")
    )

    @model_validator(mode="after")
    def deflector_contract_is_valid(self) -> "MagneticDeflector":
        if (
            si_value(self.effective_length, "meter") <= 0.0
            or si_value(self.bore_radius, "meter") <= 0.0
        ):
            raise ValueError("magnetic deflector effective length and bore radius must be positive")
        require_waveform_dimension(self.current, "ampere", "magnetic deflector current")
        self._reject_concrete_drive_control("current")
        self._validate_effective_prescribed_field_binding(
            binding=self.effective_field_binding,
            drive=self.current,
            drive_name="current",
            component_label="magnetic-deflector",
        )
        if self.response_map_reference is not None:
            if self.effective_field_binding is not None:
                raise ValueError(
                    "magnetic deflector effective_field_binding and "
                    "response_map_reference are mutually exclusive"
                )
            if not isinstance(self.current, Constant):
                raise ValueError(
                    "static dipole response calibration requires a Constant current waveform"
                )
            if self.current.uncertainty is None:
                raise ValueError(
                    "static dipole response calibration requires explicit current uncertainty"
                )
            if not self.current.uncertainty.source.strip():
                raise ValueError(
                    "static dipole response calibration current uncertainty requires a source"
                )
            if (
                STATIC_DIPOLE_STRENGTH_CALIBRATION_APPROXIMATION
                not in self.approximation_flags
            ):
                raise ValueError(
                    "static dipole response calibration requires approximation flag "
                    f"{STATIC_DIPOLE_STRENGTH_CALIBRATION_APPROXIMATION!r}"
                )
        return self


class RFElement(PhysicalComponent):
    type: Literal["rf_element"] = "rf_element"
    mode: str = Field(min_length=1)
    effective_length: Length
    drive: Waveform
    transit_time_model: Literal["none", "analytical", "field_resolved"] = "field_resolved"
    gui: GuiRepresentation = Field(default_factory=lambda: GuiRepresentation(category="rf"))

    @model_validator(mode="after")
    def rf_element_is_valid(self) -> "RFElement":
        if si_value(self.effective_length, "meter") <= 0.0:
            raise ValueError("RF element length must be positive")
        require_waveform_dimension(self.drive, "volt", "RF drive")
        self._reject_concrete_drive_control("drive")
        return self


class Aperture(PhysicalComponent):
    type: Literal["aperture"] = "aperture"
    shape: Literal["circular", "rectangular", "annular", "custom"]
    opening: tuple[Length, Length]
    thickness: Length = Field(default_factory=lambda: 0.0 * u.m)
    interaction: Literal["absorb", "record_and_absorb"] = "record_and_absorb"
    gui: GuiRepresentation = Field(default_factory=lambda: GuiRepresentation(category="aperture"))

    @model_validator(mode="after")
    def aperture_dimensions_are_valid(self) -> "Aperture":
        opening_m = tuple(si_value(value, "meter") for value in self.opening)
        if any(value <= 0.0 for value in opening_m):
            raise ValueError("aperture opening dimensions must be positive")
        if si_value(self.thickness, "meter") < 0.0:
            raise ValueError("aperture thickness cannot be negative")
        if self.shape == "circular" and not math.isclose(
            opening_m[0], opening_m[1], rel_tol=1e-12, abs_tol=0.0
        ):
            raise ValueError("circular aperture opening must repeat one radius as (radius, radius)")
        if self.shape == "annular" and opening_m[0] >= opening_m[1]:
            raise ValueError("annular aperture opening must be (inner_radius, outer_radius)")
        return self


class SolidBoxGeometry(StrictModel):
    """Closed axis-aligned box in the owning component's oriented local frame."""

    type: Literal["box"] = "box"
    half_extent: tuple[Length, Length, Length]

    @model_validator(mode="after")
    def dimensions_are_positive(self) -> "SolidBoxGeometry":
        if any(si_value(value, "meter") <= 0.0 for value in self.half_extent):
            raise ValueError("solid box half extents must be positive")
        return self


class SolidCylinderGeometry(StrictModel):
    """Closed finite cylinder whose axis is the owning local-frame z axis."""

    type: Literal["finite_cylinder"] = "finite_cylinder"
    radius: Length
    half_length: Length

    @model_validator(mode="after")
    def dimensions_are_positive(self) -> "SolidCylinderGeometry":
        if si_value(self.radius, "meter") <= 0.0:
            raise ValueError("solid cylinder radius must be positive")
        if si_value(self.half_length, "meter") <= 0.0:
            raise ValueError("solid cylinder half_length must be positive")
        return self


SolidGeometry = Annotated[
    Union[SolidBoxGeometry, SolidCylinderGeometry],
    Field(discriminator="type"),
]


class SolidBoundary(PhysicalComponent):
    """Finite analytic absorbing solid; no material transport is implied."""

    type: Literal["solid_boundary"] = "solid_boundary"
    geometry: SolidGeometry
    interaction: Literal["absorb", "record_and_absorb"] = "record_and_absorb"
    material_response: Literal[
        "terminal_absorption_no_reflection_scattering_or_secondary_emission"
    ] = "terminal_absorption_no_reflection_scattering_or_secondary_emission"
    field_references: list[str] = Field(default_factory=list, max_length=0)
    controls: list[ControlChannel] = Field(default_factory=list, max_length=0)
    materials: list[MaterialDeclaration] = Field(min_length=1, max_length=1)
    provenance: ParameterProvenance
    response_map_reference: Literal[None] = None
    approximation_flags: list[str] = Field(
        default_factory=lambda: [
            "absorbing_boundary_no_reflection_scattering_or_secondary_emission",
            "bounded_time_subdivision_solid_entry_search",
        ]
    )
    validity: ValidityDeclaration = Field(
        default_factory=lambda: ValidityDeclaration(
            statement=(
                "finite analytic boundary collision geometry only; material response is "
                "terminal absorption"
            ),
            minimum_fidelity="F0",
            calibrated=False,
        )
    )
    gui: GuiRepresentation = Field(default_factory=lambda: GuiRepresentation(category="solid"))

    @model_validator(mode="after")
    def solid_contract_is_explicit(self) -> "SolidBoundary":
        if self.provenance.source_class == "generic":
            raise ValueError("solid boundary requires explicit non-generic parameter provenance")
        return self


class ObservationPlane(PhysicalComponent):
    type: Literal["observation_plane"] = "observation_plane"
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    half_extent: tuple[Length, Length]
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="diagnostic")
    )

    @model_validator(mode="after")
    def plane_geometry_is_valid(self) -> "ObservationPlane":
        norm = math.sqrt(sum(component * component for component in self.normal))
        if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("observation-plane normal must have unit norm")
        if any(si_value(value, "meter") <= 0.0 for value in self.half_extent):
            raise ValueError("observation-plane extents must be positive")
        return self


class FieldRegion(PhysicalComponent):
    """Physical placement/validity wrapper around one or more named fields."""

    type: Literal["field_region"] = "field_region"
    reference_kind: Literal["analytical", "imported_3d", "custom_scripted"]
    gui: GuiRepresentation = Field(default_factory=lambda: GuiRepresentation(category="field"))

    @model_validator(mode="after")
    def field_is_referenced(self) -> "FieldRegion":
        if not self.field_references:
            raise ValueError("field_region requires at least one named field reference")
        return self


class CustomFieldReference(PhysicalComponent):
    """Isolated scripted-field contract; executable code is never embedded in JSON."""

    type: Literal["custom_field_reference"] = "custom_field_reference"
    language: Literal["python"] = "python"
    source_uri: str = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cpu_entry_point: str = Field(min_length=1)
    gpu_entry_point: str | None = Field(default=None, min_length=1)
    electric_field_unit: str = Field(default="V/m", min_length=1)
    magnetic_field_unit: str = Field(default="T", min_length=1)
    differentiability: Literal["unknown", "piecewise", "c0", "c1", "c2_or_better"]
    continuity: Literal["unknown", "discontinuous", "continuous"]
    singularity_handling: str = Field(min_length=1)
    boundary_behavior: Literal["error", "zero", "explicit_extrapolation"]
    gui: GuiRepresentation = Field(
        default_factory=lambda: GuiRepresentation(category="custom_field")
    )

    @model_validator(mode="after")
    def field_units_are_physical(self) -> "CustomFieldReference":
        try:
            (1.0 * u(self.electric_field_unit)).to("volt / meter")
            (1.0 * u(self.magnetic_field_unit)).to("tesla")
        except Exception as exc:
            raise ValueError("custom field units must describe electric and magnetic field strength") from exc
        return self


ComponentModel = Annotated[
    Union[
        MagneticRoundLens,
        ElectrostaticLens,
        ElectrostaticAccelerator,
        Biprism,
        MultipoleElement,
        MagneticDeflector,
        RFElement,
        Aperture,
        SolidBoundary,
        ObservationPlane,
        FieldRegion,
        CustomFieldReference,
    ],
    Field(discriminator="type"),
]
