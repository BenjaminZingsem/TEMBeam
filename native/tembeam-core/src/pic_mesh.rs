//! Internal FP64 electrostatic PIC mesh oracle.
//!
//! This module owns only the particle-to-mesh, grounded-box Poisson, mesh-field,
//! and mesh-to-particle operations. It intentionally does not advance particle
//! time state or provide a public Python/schema surface.

use crate::core::SimulationError;

/// Versioned internal mesh contract.
pub const ELECTROSTATIC_PIC_CIC_DIRICHLET_V1: &str = "electrostatic_pic_cic_dirichlet.v1";

/// Vacuum electric permittivity used by the native electrostatic mesh oracle.
pub const VACUUM_PERMITTIVITY_F_PER_M: f64 = 8.854_187_812_8e-12;

/// Legacy allocation-policy value retained for source compatibility.
///
/// It is not enforced. Mesh allocation is limited by checked address-space
/// arithmetic and the memory available to the process.
#[deprecated(note = "PIC meshes are hardware-limited; this legacy value is not enforced")]
pub const ELECTROSTATIC_PIC_MAX_FINE_NODES_V1: usize = 4_194_304;

/// Uniform Cartesian nodal mesh with fixed zero-potential boundary nodes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectrostaticPicMeshSpecV1 {
    /// Coordinate of node `(0, 0, 0)`, in metres.
    pub origin_m: [f64; 3],
    /// Positive uniform spacing on each Cartesian axis, in metres.
    pub spacing_m: [f64; 3],
    /// Finest-level node counts, including both boundary faces.
    pub node_counts: [usize; 3],
    /// Number of geometric multigrid levels, including the finest level.
    pub multigrid_levels: usize,
}

impl ElectrostaticPicMeshSpecV1 {
    /// Validate the grid and return its checked node count.
    pub fn validate(self) -> Result<usize, SimulationError> {
        for axis in 0..3 {
            if !self.origin_m[axis].is_finite() {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC mesh origin axis {axis} must be finite"
                )));
            }
            let inverse_square = 1.0 / self.spacing_m[axis].powi(2);
            if !self.spacing_m[axis].is_finite()
                || self.spacing_m[axis] <= 0.0
                || !inverse_square.is_finite()
                || inverse_square <= 0.0
            {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC mesh spacing axis {axis} must have a finite positive representable inverse square"
                )));
            }
            if self.node_counts[axis] < 5 {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC finest node count axis {axis} must be at least 5 for a complete interior CIC stencil"
                )));
            }
        }
        if self.multigrid_levels < 2 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC requires at least two geometric multigrid levels".to_owned(),
            ));
        }

        let mut counts = self.node_counts;
        let mut spacing = self.spacing_m;
        for transition in 1..self.multigrid_levels {
            for (axis, count) in counts.iter_mut().enumerate() {
                if (*count - 1) % 2 != 0 {
                    return Err(SimulationError::InvalidInput(format!(
                        "electrostatic PIC node count {} on axis {axis} is not coarsenable at hierarchy transition {transition}",
                        *count
                    )));
                }
                *count = (*count + 1) / 2;
                if *count < 3 {
                    return Err(SimulationError::InvalidInput(format!(
                        "electrostatic PIC hierarchy transition {transition} leaves fewer than 3 nodes on axis {axis}"
                    )));
                }
                spacing[axis] *= 2.0;
                let inverse_square = 1.0 / spacing[axis].powi(2);
                if !spacing[axis].is_finite()
                    || !inverse_square.is_finite()
                    || inverse_square <= 0.0
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "electrostatic PIC coarsened spacing axis {axis} is not representable at hierarchy transition {transition}"
                    )));
                }
            }
        }

        checked_node_count(self.node_counts)
    }

    /// Cell volume on the finest level.
    pub fn cell_volume_m3(self) -> Result<f64, SimulationError> {
        self.validate()?;
        let value = self.spacing_m[0] * self.spacing_m[1] * self.spacing_m[2];
        if !value.is_finite() || value <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC cell volume must be finite and positive".to_owned(),
            ));
        }
        Ok(value)
    }

    /// Closed particle-support interval whose CIC vertices are all interior.
    pub fn complete_cic_support_bounds_m(self) -> Result<[[f64; 2]; 3], SimulationError> {
        self.validate()?;
        let mut bounds = [[0.0; 2]; 3];
        for (axis, bound) in bounds.iter_mut().enumerate() {
            bound[0] = self.origin_m[axis] + self.spacing_m[axis];
            bound[1] =
                self.origin_m[axis] + self.spacing_m[axis] * (self.node_counts[axis] - 2) as f64;
            if !bound[0].is_finite() || !bound[1].is_finite() || bound[1] < bound[0] {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC support bounds axis {axis} are not representable"
                )));
            }
        }
        Ok(bounds)
    }
}

/// Explicit geometric-multigrid controls for the FP64 CPU oracle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectrostaticPicPoissonConfigV1 {
    /// Relative RMS charge-density residual tolerance.
    pub relative_tolerance: f64,
    /// Absolute RMS charge-density residual tolerance, in C/m^3.
    pub absolute_tolerance_c_per_m3: f64,
    /// Maximum number of finest-level V-cycles.
    pub max_v_cycles: usize,
    /// Weighted-Jacobi sweeps before coarse-grid correction.
    pub pre_smoothing_sweeps: usize,
    /// Weighted-Jacobi sweeps after coarse-grid correction.
    pub post_smoothing_sweeps: usize,
    /// Weighted-Jacobi sweeps on the coarsest grid.
    pub coarse_smoothing_sweeps: usize,
    /// Weighted-Jacobi relaxation weight.
    pub jacobi_weight: f64,
}

impl Default for ElectrostaticPicPoissonConfigV1 {
    fn default() -> Self {
        Self {
            relative_tolerance: 1.0e-10,
            absolute_tolerance_c_per_m3: 0.0,
            max_v_cycles: 100,
            pre_smoothing_sweeps: 3,
            post_smoothing_sweeps: 3,
            coarse_smoothing_sweeps: 64,
            jacobi_weight: 2.0 / 3.0,
        }
    }
}

impl ElectrostaticPicPoissonConfigV1 {
    fn validate(self) -> Result<(), SimulationError> {
        if !self.relative_tolerance.is_finite() || self.relative_tolerance <= 0.0 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC relative Poisson tolerance must be finite and positive"
                    .to_owned(),
            ));
        }
        if !self.absolute_tolerance_c_per_m3.is_finite() || self.absolute_tolerance_c_per_m3 < 0.0 {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC absolute Poisson tolerance must be finite and non-negative"
                    .to_owned(),
            ));
        }
        if self.max_v_cycles == 0
            || self.pre_smoothing_sweeps == 0
            || self.post_smoothing_sweeps == 0
            || self.coarse_smoothing_sweeps == 0
        {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC multigrid iteration counts must be positive".to_owned(),
            ));
        }
        if !self.jacobi_weight.is_finite() || self.jacobi_weight <= 0.0 || self.jacobi_weight >= 1.0
        {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC Jacobi weight must be finite and strictly between zero and one"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Residual evidence returned only after a converged Poisson solve.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrostaticPicPoissonDiagnosticsV1 {
    pub v_cycle_count: usize,
    pub charge_density_rms_c_per_m3: f64,
    pub residual_rms_c_per_m3: f64,
    pub residual_linf_c_per_m3: f64,
    pub normalized_residual_rms: f64,
    pub requested_relative_tolerance: f64,
    pub requested_absolute_tolerance_c_per_m3: f64,
    pub converged: bool,
}

/// Converged grounded-box potential and its solver evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrostaticPicPoissonSolutionV1 {
    pub potential_v: Vec<f64>,
    pub diagnostics: ElectrostaticPicPoissonDiagnosticsV1,
}

/// Charge, boundary, and Poisson diagnostics for a complete mesh operation.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrostaticPicMeshDiagnosticsV1 {
    pub represented_charge_c: f64,
    pub deposited_charge_c: f64,
    pub absolute_charge_deposition_error_c: f64,
    pub boundary_potential_linf_v: f64,
    pub maximum_boundary_normal_electric_field_v_per_m: f64,
    pub gauss_flux_charge_c: f64,
    pub gauss_flux_charge_residual_c: f64,
    pub poisson: ElectrostaticPicPoissonDiagnosticsV1,
}

/// Explicit numerical-method metadata for the internal mesh oracle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElectrostaticPicMeshMetadataV1 {
    pub contract_version: &'static str,
    pub precision: &'static str,
    pub boundary_condition: &'static str,
    pub charge_deposition: &'static str,
    pub field_gather: &'static str,
    pub field_gradient: &'static str,
    pub poisson_operator: &'static str,
    pub poisson_solver: &'static str,
    pub cic_upper_support_tie_policy: &'static str,
}

/// Complete output of one deposit/solve/field/gather operation.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectrostaticPicMeshOutcomeV1 {
    pub charge_density_c_per_m3: Vec<f64>,
    pub potential_v: Vec<f64>,
    pub electric_field_v_per_m: Vec<[f64; 3]>,
    pub gathered_electric_field_v_per_m: Vec<[f64; 3]>,
    pub diagnostics: ElectrostaticPicMeshDiagnosticsV1,
    pub metadata: ElectrostaticPicMeshMetadataV1,
}

#[derive(Debug, Clone)]
struct GridLevel {
    counts: [usize; 3],
    spacing_m: [f64; 3],
    rhs_v_per_m2: Vec<f64>,
    potential_v: Vec<f64>,
    scratch_v: Vec<f64>,
    residual_v_per_m2: Vec<f64>,
}

impl GridLevel {
    fn new(counts: [usize; 3], spacing_m: [f64; 3]) -> Result<Self, SimulationError> {
        let node_count = checked_node_count(counts)?;
        for (axis, spacing) in spacing_m.iter().enumerate() {
            let inverse_square = 1.0 / spacing.powi(2);
            if !spacing.is_finite()
                || *spacing <= 0.0
                || !inverse_square.is_finite()
                || inverse_square <= 0.0
            {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC level spacing axis {axis} must have a finite positive representable inverse square"
                )));
            }
        }
        Ok(Self {
            counts,
            spacing_m,
            rhs_v_per_m2: zeroed_f64(node_count, "multigrid right-hand side")?,
            potential_v: zeroed_f64(node_count, "multigrid potential")?,
            scratch_v: zeroed_f64(node_count, "multigrid scratch")?,
            residual_v_per_m2: zeroed_f64(node_count, "multigrid residual")?,
        })
    }
}

fn zeroed_f64(length: usize, purpose: &str) -> Result<Vec<f64>, SimulationError> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|error| {
        SimulationError::BackendFailure(format!(
            "electrostatic PIC could not allocate {length} FP64 values for {purpose}: {error}"
        ))
    })?;
    values.resize(length, 0.0);
    Ok(values)
}

fn zeroed_vector3(length: usize, purpose: &str) -> Result<Vec<[f64; 3]>, SimulationError> {
    let mut values = Vec::new();
    values.try_reserve_exact(length).map_err(|error| {
        SimulationError::BackendFailure(format!(
            "electrostatic PIC could not allocate {length} three-component FP64 values for {purpose}: {error}"
        ))
    })?;
    values.resize(length, [0.0; 3]);
    Ok(values)
}

fn checked_node_count(counts: [usize; 3]) -> Result<usize, SimulationError> {
    counts[0]
        .checked_mul(counts[1])
        .and_then(|value| value.checked_mul(counts[2]))
        .ok_or_else(|| {
            SimulationError::InvalidInput(
                "electrostatic PIC mesh node-count product overflow".to_owned(),
            )
        })
}

#[inline]
fn index(counts: [usize; 3], i: usize, j: usize, k: usize) -> usize {
    i + counts[0] * (j + counts[1] * k)
}

fn validate_grid_values(
    name: &str,
    values: &[f64],
    spec: ElectrostaticPicMeshSpecV1,
) -> Result<(), SimulationError> {
    let expected = spec.validate()?;
    if values.len() != expected {
        return Err(SimulationError::InvalidInput(format!(
            "electrostatic PIC {name} length {} does not match mesh node count {expected}",
            values.len()
        )));
    }
    if let Some((node, _)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(SimulationError::InvalidInput(format!(
            "electrostatic PIC {name} node {node} must be finite"
        )));
    }
    Ok(())
}

fn validate_vector_grid_values(
    name: &str,
    values: &[[f64; 3]],
    spec: ElectrostaticPicMeshSpecV1,
) -> Result<(), SimulationError> {
    let expected = spec.validate()?;
    if values.len() != expected {
        return Err(SimulationError::InvalidInput(format!(
            "electrostatic PIC {name} length {} does not match mesh node count {expected}",
            values.len()
        )));
    }
    for (node, value) in values.iter().enumerate() {
        for (axis, component) in value.iter().enumerate() {
            if !component.is_finite() {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC {name} node {node} axis {axis} must be finite"
                )));
            }
        }
    }
    Ok(())
}

fn ensure_scalar_boundary_zero(
    name: &str,
    values: &[f64],
    counts: [usize; 3],
) -> Result<(), SimulationError> {
    for k in 0..counts[2] {
        for j in 0..counts[1] {
            for i in 0..counts[0] {
                if (i == 0
                    || j == 0
                    || k == 0
                    || i + 1 == counts[0]
                    || j + 1 == counts[1]
                    || k + 1 == counts[2])
                    && values[index(counts, i, j, k)] != 0.0
                {
                    return Err(SimulationError::InvalidInput(format!(
                        "electrostatic PIC {name} must be exactly zero on fixed Dirichlet boundary node ({i}, {j}, {k})"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn cic_stencil(
    spec: ElectrostaticPicMeshSpecV1,
    position_m: [f64; 3],
    particle_index: usize,
) -> Result<([usize; 3], [f64; 3]), SimulationError> {
    let bounds = spec.complete_cic_support_bounds_m()?;
    let mut lower = [0_usize; 3];
    let mut fraction = [0.0; 3];
    for axis in 0..3 {
        let coordinate = position_m[axis];
        if !coordinate.is_finite() {
            return Err(SimulationError::InvalidInput(format!(
                "electrostatic PIC particle {particle_index} position axis {axis} must be finite"
            )));
        }
        if coordinate < bounds[axis][0] || coordinate > bounds[axis][1] {
            return Err(SimulationError::InvalidInput(format!(
                "electrostatic PIC particle {particle_index} position axis {axis}={coordinate} m lies outside complete CIC support [{}, {}] m",
                bounds[axis][0], bounds[axis][1]
            )));
        }
        if coordinate == bounds[axis][1] {
            lower[axis] = spec.node_counts[axis] - 3;
            fraction[axis] = 1.0;
        } else {
            let mesh_coordinate = (coordinate - spec.origin_m[axis]) / spec.spacing_m[axis];
            let cell = mesh_coordinate.floor();
            if !cell.is_finite() || cell < 1.0 || cell > (spec.node_counts[axis] - 3) as f64 {
                return Err(SimulationError::InvalidInput(format!(
                    "electrostatic PIC particle {particle_index} axis {axis} cannot be mapped to an interior CIC cell"
                )));
            }
            lower[axis] = cell as usize;
            fraction[axis] = mesh_coordinate - cell;
            if !fraction[axis].is_finite() || fraction[axis] < 0.0 || fraction[axis] > 1.0 {
                return Err(SimulationError::NumericalFailure(format!(
                    "electrostatic PIC particle {particle_index} CIC fraction axis {axis} became invalid"
                )));
            }
        }
    }
    Ok((lower, fraction))
}

/// Deposit explicit weighted-marker charge with trilinear CIC weights.
///
/// The right endpoint of each complete-support interval is closed and is
/// assigned to the immediately lower cell with interpolation fraction one.
pub fn deposit_electrostatic_pic_cic_cpu_v1(
    spec: ElectrostaticPicMeshSpecV1,
    positions_m: &[[f64; 3]],
    weights: &[f64],
    base_charge_c: f64,
) -> Result<Vec<f64>, SimulationError> {
    let node_count = spec.validate()?;
    if positions_m.is_empty() {
        return Err(SimulationError::InvalidInput(
            "electrostatic PIC CIC deposition requires at least one marker".to_owned(),
        ));
    }
    if positions_m.len() != weights.len() {
        return Err(SimulationError::InvalidInput(format!(
            "electrostatic PIC positions length {} does not match weights length {}",
            positions_m.len(),
            weights.len()
        )));
    }
    if !base_charge_c.is_finite() || base_charge_c == 0.0 {
        return Err(SimulationError::InvalidInput(
            "electrostatic PIC base charge must be finite and non-zero".to_owned(),
        ));
    }
    let inverse_cell_volume = 1.0 / spec.cell_volume_m3()?;
    if !inverse_cell_volume.is_finite() {
        return Err(SimulationError::InvalidInput(
            "electrostatic PIC inverse cell volume is not representable".to_owned(),
        ));
    }
    let mut charge_density = zeroed_f64(node_count, "charge density")?;
    for (particle_index, (&position, &weight)) in positions_m.iter().zip(weights).enumerate() {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(SimulationError::InvalidInput(format!(
                "electrostatic PIC marker weight {particle_index} must be finite and positive"
            )));
        }
        let marker_density = base_charge_c * weight * inverse_cell_volume;
        if !marker_density.is_finite() || marker_density == 0.0 {
            return Err(SimulationError::NumericalFailure(format!(
                "electrostatic PIC marker charge density {particle_index} is not finite and non-zero representable"
            )));
        }
        let (lower, fraction) = cic_stencil(spec, position, particle_index)?;
        for dz in 0..=1 {
            let wz = if dz == 0 {
                1.0 - fraction[2]
            } else {
                fraction[2]
            };
            for dy in 0..=1 {
                let wy = if dy == 0 {
                    1.0 - fraction[1]
                } else {
                    fraction[1]
                };
                for dx in 0..=1 {
                    let wx = if dx == 0 {
                        1.0 - fraction[0]
                    } else {
                        fraction[0]
                    };
                    let node = index(
                        spec.node_counts,
                        lower[0] + dx,
                        lower[1] + dy,
                        lower[2] + dz,
                    );
                    charge_density[node] += marker_density * wx * wy * wz;
                    if !charge_density[node].is_finite() {
                        return Err(SimulationError::NumericalFailure(format!(
                            "electrostatic PIC accumulated charge density became non-finite at node {node}"
                        )));
                    }
                }
            }
        }
    }
    ensure_scalar_boundary_zero(
        "deposited charge density",
        &charge_density,
        spec.node_counts,
    )?;
    Ok(charge_density)
}

fn apply_operator(level: &GridLevel, input: &[f64], output: &mut [f64]) {
    output.fill(0.0);
    let [nx, ny, nz] = level.counts;
    let inv_h2 = [
        1.0 / level.spacing_m[0].powi(2),
        1.0 / level.spacing_m[1].powi(2),
        1.0 / level.spacing_m[2].powi(2),
    ];
    let diagonal = 2.0 * (inv_h2[0] + inv_h2[1] + inv_h2[2]);
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let center = index(level.counts, i, j, k);
                output[center] = diagonal * input[center]
                    - inv_h2[0]
                        * (input[index(level.counts, i - 1, j, k)]
                            + input[index(level.counts, i + 1, j, k)])
                    - inv_h2[1]
                        * (input[index(level.counts, i, j - 1, k)]
                            + input[index(level.counts, i, j + 1, k)])
                    - inv_h2[2]
                        * (input[index(level.counts, i, j, k - 1)]
                            + input[index(level.counts, i, j, k + 1)]);
            }
        }
    }
}

/// Apply the grounded-boundary seven-point `-L_h` operator.
pub fn apply_electrostatic_pic_negative_laplacian_cpu_v1(
    spec: ElectrostaticPicMeshSpecV1,
    potential_v: &[f64],
) -> Result<Vec<f64>, SimulationError> {
    validate_grid_values("potential", potential_v, spec)?;
    ensure_scalar_boundary_zero("potential", potential_v, spec.node_counts)?;
    let level = GridLevel::new(spec.node_counts, spec.spacing_m)?;
    let mut output = zeroed_f64(potential_v.len(), "negative-Laplacian output")?;
    apply_operator(&level, potential_v, &mut output);
    if output.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC negative-Laplacian result became non-finite".to_owned(),
        ));
    }
    Ok(output)
}

fn smooth_weighted_jacobi(level: &mut GridLevel, sweeps: usize, weight: f64) {
    let [nx, ny, nz] = level.counts;
    let inv_h2 = [
        1.0 / level.spacing_m[0].powi(2),
        1.0 / level.spacing_m[1].powi(2),
        1.0 / level.spacing_m[2].powi(2),
    ];
    let diagonal = 2.0 * (inv_h2[0] + inv_h2[1] + inv_h2[2]);
    for _ in 0..sweeps {
        level.scratch_v.fill(0.0);
        for k in 1..nz - 1 {
            for j in 1..ny - 1 {
                for i in 1..nx - 1 {
                    let center = index(level.counts, i, j, k);
                    let unrelaxed = (level.rhs_v_per_m2[center]
                        + inv_h2[0]
                            * (level.potential_v[index(level.counts, i - 1, j, k)]
                                + level.potential_v[index(level.counts, i + 1, j, k)])
                        + inv_h2[1]
                            * (level.potential_v[index(level.counts, i, j - 1, k)]
                                + level.potential_v[index(level.counts, i, j + 1, k)])
                        + inv_h2[2]
                            * (level.potential_v[index(level.counts, i, j, k - 1)]
                                + level.potential_v[index(level.counts, i, j, k + 1)]))
                        / diagonal;
                    level.scratch_v[center] =
                        (1.0 - weight) * level.potential_v[center] + weight * unrelaxed;
                }
            }
        }
        std::mem::swap(&mut level.potential_v, &mut level.scratch_v);
    }
}

fn compute_residual(level: &mut GridLevel) {
    let potential = &level.potential_v;
    let mut applied = std::mem::take(&mut level.scratch_v);
    apply_operator(level, potential, &mut applied);
    level.residual_v_per_m2.fill(0.0);
    let [nx, ny, nz] = level.counts;
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let node = index(level.counts, i, j, k);
                level.residual_v_per_m2[node] = level.rhs_v_per_m2[node] - applied[node];
            }
        }
    }
    level.scratch_v = applied;
}

fn restrict_full_weighting(fine: &GridLevel, coarse: &mut GridLevel) {
    coarse.rhs_v_per_m2.fill(0.0);
    let [cnx, cny, cnz] = coarse.counts;
    for ck in 1..cnz - 1 {
        for cj in 1..cny - 1 {
            for ci in 1..cnx - 1 {
                let fi = 2 * ci;
                let fj = 2 * cj;
                let fk = 2 * ck;
                let mut sum = 0.0;
                for dz in 0..3 {
                    let wz = if dz == 1 { 2.0 } else { 1.0 };
                    for dy in 0..3 {
                        let wy = if dy == 1 { 2.0 } else { 1.0 };
                        for dx in 0..3 {
                            let wx = if dx == 1 { 2.0 } else { 1.0 };
                            sum += wx
                                * wy
                                * wz
                                * fine.residual_v_per_m2
                                    [index(fine.counts, fi + dx - 1, fj + dy - 1, fk + dz - 1)];
                        }
                    }
                }
                let coarse_node = index(coarse.counts, ci, cj, ck);
                coarse.rhs_v_per_m2[coarse_node] = sum / 64.0;
            }
        }
    }
    coarse.potential_v.fill(0.0);
}

fn interpolation_axis(fine_index: usize, coarse_count: usize) -> [(usize, f64); 2] {
    if fine_index % 2 == 0 {
        [(fine_index / 2, 1.0), (fine_index / 2, 0.0)]
    } else {
        let lower = fine_index / 2;
        [(lower, 0.5), ((lower + 1).min(coarse_count - 1), 0.5)]
    }
}

fn prolongate_and_add(coarse: &GridLevel, fine: &mut GridLevel) {
    let [fnx, fny, fnz] = fine.counts;
    for fk in 1..fnz - 1 {
        let z = interpolation_axis(fk, coarse.counts[2]);
        for fj in 1..fny - 1 {
            let y = interpolation_axis(fj, coarse.counts[1]);
            for fi in 1..fnx - 1 {
                let x = interpolation_axis(fi, coarse.counts[0]);
                let mut correction = 0.0;
                for &(ck, wz) in &z {
                    for &(cj, wy) in &y {
                        for &(ci, wx) in &x {
                            correction +=
                                wx * wy * wz * coarse.potential_v[index(coarse.counts, ci, cj, ck)];
                        }
                    }
                }
                fine.potential_v[index(fine.counts, fi, fj, fk)] += correction;
            }
        }
    }
}

fn v_cycle(levels: &mut [GridLevel], level_index: usize, config: ElectrostaticPicPoissonConfigV1) {
    if level_index + 1 == levels.len() {
        smooth_weighted_jacobi(
            &mut levels[level_index],
            config.coarse_smoothing_sweeps,
            config.jacobi_weight,
        );
        return;
    }

    smooth_weighted_jacobi(
        &mut levels[level_index],
        config.pre_smoothing_sweeps,
        config.jacobi_weight,
    );
    compute_residual(&mut levels[level_index]);
    let (fine_levels, coarse_levels) = levels.split_at_mut(level_index + 1);
    restrict_full_weighting(&fine_levels[level_index], &mut coarse_levels[0]);
    v_cycle(levels, level_index + 1, config);
    let (fine_levels, coarse_levels) = levels.split_at_mut(level_index + 1);
    prolongate_and_add(&coarse_levels[0], &mut fine_levels[level_index]);
    smooth_weighted_jacobi(
        &mut levels[level_index],
        config.post_smoothing_sweeps,
        config.jacobi_weight,
    );
}

fn residual_norms(level: &mut GridLevel) -> Result<(f64, f64), SimulationError> {
    compute_residual(level);
    let [nx, ny, nz] = level.counts;
    let mut maximum = 0.0_f64;
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let value = level.residual_v_per_m2[index(level.counts, i, j, k)]
                    * VACUUM_PERMITTIVITY_F_PER_M;
                if !value.is_finite() {
                    return Err(SimulationError::NumericalFailure(
                        "electrostatic PIC Poisson residual contains a non-finite value".to_owned(),
                    ));
                }
                maximum = maximum.max(value.abs());
            }
        }
    }
    let count = (nx - 2) * (ny - 2) * (nz - 2);
    let counts = level.counts;
    let residual_values = level.residual_v_per_m2.as_slice();
    let residuals = (1..nz - 1).flat_map(|k| {
        (1..ny - 1).flat_map(move |j| {
            (1..nx - 1)
                .map(move |i| residual_values[index(counts, i, j, k)] * VACUUM_PERMITTIVITY_F_PER_M)
        })
    });
    let rms = scaled_rms(residuals, count, "Poisson residual")?;
    Ok((rms, maximum))
}

fn scaled_rms<I>(values: I, count: usize, context: &str) -> Result<f64, SimulationError>
where
    I: Iterator<Item = f64>,
{
    let mut scale = 0.0_f64;
    let mut scaled_sum_squares = 1.0_f64;
    for value in values {
        let absolute = value.abs();
        if !absolute.is_finite() {
            return Err(SimulationError::NumericalFailure(format!(
                "electrostatic PIC {context} contains a non-finite value"
            )));
        }
        if absolute != 0.0 {
            if scale < absolute {
                let ratio = scale / absolute;
                scaled_sum_squares = 1.0 + scaled_sum_squares * ratio * ratio;
                scale = absolute;
            } else {
                let ratio = absolute / scale;
                scaled_sum_squares += ratio * ratio;
            }
        }
    }
    let rms = if scale == 0.0 {
        0.0
    } else {
        scale * (scaled_sum_squares / count as f64).sqrt()
    };
    if !rms.is_finite() {
        return Err(SimulationError::NumericalFailure(format!(
            "electrostatic PIC {context} RMS is not representable"
        )));
    }
    Ok(rms)
}

fn interior_rms(values: &[f64], counts: [usize; 3]) -> Result<f64, SimulationError> {
    let [nx, ny, nz] = counts;
    let count = (nx - 2) * (ny - 2) * (nz - 2);
    let values = (1..nz - 1).flat_map(|k| {
        (1..ny - 1).flat_map(move |j| (1..nx - 1).map(move |i| values[index(counts, i, j, k)]))
    });
    scaled_rms(values, count, "grid")
}

fn build_levels(spec: ElectrostaticPicMeshSpecV1) -> Result<Vec<GridLevel>, SimulationError> {
    spec.validate()?;
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(spec.multigrid_levels)
        .map_err(|error| {
            SimulationError::BackendFailure(format!(
                "electrostatic PIC could not allocate {} multigrid level descriptors: {error}",
                spec.multigrid_levels
            ))
        })?;
    let mut counts = spec.node_counts;
    let mut spacing = spec.spacing_m;
    for _ in 0..spec.multigrid_levels {
        levels.push(GridLevel::new(counts, spacing)?);
        counts = counts.map(|value| (value + 1) / 2);
        spacing = spacing.map(|value| 2.0 * value);
        if spacing.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::InvalidInput(
                "electrostatic PIC coarsened hierarchy spacing is not representable".to_owned(),
            ));
        }
    }
    Ok(levels)
}

/// Solve `-epsilon_0 L_h phi = rho` with homogeneous Dirichlet faces.
pub fn solve_electrostatic_pic_dirichlet_cpu_v1(
    spec: ElectrostaticPicMeshSpecV1,
    charge_density_c_per_m3: &[f64],
    config: ElectrostaticPicPoissonConfigV1,
) -> Result<ElectrostaticPicPoissonSolutionV1, SimulationError> {
    validate_grid_values("charge density", charge_density_c_per_m3, spec)?;
    ensure_scalar_boundary_zero("charge density", charge_density_c_per_m3, spec.node_counts)?;
    config.validate()?;
    let mut levels = build_levels(spec)?;
    for (rhs, rho) in levels[0]
        .rhs_v_per_m2
        .iter_mut()
        .zip(charge_density_c_per_m3)
    {
        *rhs = *rho / VACUUM_PERMITTIVITY_F_PER_M;
        if !rhs.is_finite() {
            return Err(SimulationError::NumericalFailure(
                "electrostatic PIC Poisson right-hand side is not representable".to_owned(),
            ));
        }
    }
    let rho_rms = interior_rms(charge_density_c_per_m3, spec.node_counts)?;
    let threshold = config.absolute_tolerance_c_per_m3 + config.relative_tolerance * rho_rms;
    if !threshold.is_finite() {
        return Err(SimulationError::InvalidInput(
            "electrostatic PIC combined Poisson tolerance is not representable".to_owned(),
        ));
    }

    let mut cycles = 0_usize;
    let (mut residual_rms, mut residual_linf) = residual_norms(&mut levels[0])?;
    while residual_rms > threshold && cycles < config.max_v_cycles {
        v_cycle(&mut levels, 0, config);
        cycles += 1;
        (residual_rms, residual_linf) = residual_norms(&mut levels[0])?;
        if levels[0].potential_v.iter().any(|value| !value.is_finite()) {
            return Err(SimulationError::NumericalFailure(format!(
                "electrostatic PIC Poisson potential became non-finite after V-cycle {cycles}"
            )));
        }
    }
    if residual_rms > threshold {
        return Err(SimulationError::NumericalFailure(format!(
            "electrostatic PIC Poisson solve did not converge after {} V-cycles: residual RMS {} C/m^3 exceeds threshold {} C/m^3 (relative {}, absolute {} C/m^3)",
            config.max_v_cycles,
            residual_rms,
            threshold,
            config.relative_tolerance,
            config.absolute_tolerance_c_per_m3
        )));
    }
    ensure_scalar_boundary_zero("potential", &levels[0].potential_v, spec.node_counts)?;
    let normalized = if rho_rms == 0.0 {
        if residual_rms == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        residual_rms / rho_rms
    };
    if !normalized.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC normalized Poisson residual is not finite".to_owned(),
        ));
    }
    Ok(ElectrostaticPicPoissonSolutionV1 {
        potential_v: std::mem::take(&mut levels[0].potential_v),
        diagnostics: ElectrostaticPicPoissonDiagnosticsV1 {
            v_cycle_count: cycles,
            charge_density_rms_c_per_m3: rho_rms,
            residual_rms_c_per_m3: residual_rms,
            residual_linf_c_per_m3: residual_linf,
            normalized_residual_rms: normalized,
            requested_relative_tolerance: config.relative_tolerance,
            requested_absolute_tolerance_c_per_m3: config.absolute_tolerance_c_per_m3,
            converged: true,
        },
    })
}

/// Construct nodal electric field from the converged potential with centered
/// differences on interior nodes. Boundary field nodes are exactly zero and
/// cannot be reached by a valid v1 CIC gather stencil.
pub fn compute_electrostatic_pic_field_cpu_v1(
    spec: ElectrostaticPicMeshSpecV1,
    potential_v: &[f64],
) -> Result<Vec<[f64; 3]>, SimulationError> {
    validate_grid_values("potential", potential_v, spec)?;
    ensure_scalar_boundary_zero("potential", potential_v, spec.node_counts)?;
    let [nx, ny, nz] = spec.node_counts;
    let mut field = zeroed_vector3(potential_v.len(), "electric field")?;
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let node = index(spec.node_counts, i, j, k);
                field[node][0] = -(potential_v[index(spec.node_counts, i + 1, j, k)]
                    - potential_v[index(spec.node_counts, i - 1, j, k)])
                    / (2.0 * spec.spacing_m[0]);
                field[node][1] = -(potential_v[index(spec.node_counts, i, j + 1, k)]
                    - potential_v[index(spec.node_counts, i, j - 1, k)])
                    / (2.0 * spec.spacing_m[1]);
                field[node][2] = -(potential_v[index(spec.node_counts, i, j, k + 1)]
                    - potential_v[index(spec.node_counts, i, j, k - 1)])
                    / (2.0 * spec.spacing_m[2]);
                if field[node].iter().any(|value| !value.is_finite()) {
                    return Err(SimulationError::NumericalFailure(format!(
                        "electrostatic PIC electric field became non-finite at node {node}"
                    )));
                }
            }
        }
    }
    Ok(field)
}

/// Gather nodal electric field with the same trilinear CIC weights used by
/// charge deposition.
pub fn gather_electrostatic_pic_cic_cpu_v1(
    spec: ElectrostaticPicMeshSpecV1,
    electric_field_v_per_m: &[[f64; 3]],
    positions_m: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, SimulationError> {
    validate_vector_grid_values("electric field", electric_field_v_per_m, spec)?;
    let mut gathered = Vec::new();
    gathered
        .try_reserve_exact(positions_m.len())
        .map_err(|error| {
            SimulationError::BackendFailure(format!(
                "electrostatic PIC could not allocate gathered field for {} particles: {error}",
                positions_m.len()
            ))
        })?;
    for (particle_index, &position) in positions_m.iter().enumerate() {
        let (lower, fraction) = cic_stencil(spec, position, particle_index)?;
        let mut value = [0.0; 3];
        for dz in 0..=1 {
            let wz = if dz == 0 {
                1.0 - fraction[2]
            } else {
                fraction[2]
            };
            for dy in 0..=1 {
                let wy = if dy == 0 {
                    1.0 - fraction[1]
                } else {
                    fraction[1]
                };
                for dx in 0..=1 {
                    let wx = if dx == 0 {
                        1.0 - fraction[0]
                    } else {
                        fraction[0]
                    };
                    let node = index(
                        spec.node_counts,
                        lower[0] + dx,
                        lower[1] + dy,
                        lower[2] + dz,
                    );
                    let shape = wx * wy * wz;
                    for (component, node_component) in
                        value.iter_mut().zip(electric_field_v_per_m[node])
                    {
                        *component += node_component * shape;
                    }
                }
            }
        }
        if value.iter().any(|component| !component.is_finite()) {
            return Err(SimulationError::NumericalFailure(format!(
                "electrostatic PIC gathered field became non-finite for particle {particle_index}"
            )));
        }
        gathered.push(value);
    }
    Ok(gathered)
}

fn represented_charge(weights: &[f64], base_charge_c: f64) -> Result<f64, SimulationError> {
    let mut sum = 0.0;
    for (index, &weight) in weights.iter().enumerate() {
        if !weight.is_finite() || weight <= 0.0 {
            return Err(SimulationError::InvalidInput(format!(
                "electrostatic PIC marker weight {index} must be finite and positive"
            )));
        }
        sum += weight;
        if !sum.is_finite() {
            return Err(SimulationError::NumericalFailure(
                "electrostatic PIC represented weight sum became non-finite".to_owned(),
            ));
        }
    }
    let charge = base_charge_c * sum;
    if !charge.is_finite() || charge == 0.0 {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC represented charge is not finite and non-zero representable"
                .to_owned(),
        ));
    }
    Ok(charge)
}

fn sum_grid(values: &[f64]) -> Result<f64, SimulationError> {
    let mut sum = 0.0;
    for value in values {
        sum += value;
        if !sum.is_finite() {
            return Err(SimulationError::NumericalFailure(
                "electrostatic PIC grid reduction became non-finite".to_owned(),
            ));
        }
    }
    Ok(sum)
}

fn boundary_diagnostics(spec: ElectrostaticPicMeshSpecV1, potential_v: &[f64]) -> (f64, f64, f64) {
    let [nx, ny, nz] = spec.node_counts;
    let mut boundary_potential = 0.0_f64;
    let mut maximum_normal_field = 0.0_f64;
    let mut flux_v_m = 0.0;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if i == 0 || j == 0 || k == 0 || i + 1 == nx || j + 1 == ny || k + 1 == nz {
                    boundary_potential =
                        boundary_potential.max(potential_v[index(spec.node_counts, i, j, k)].abs());
                }
            }
        }
    }
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            let left = potential_v[index(spec.node_counts, 1, j, k)] / spec.spacing_m[0];
            let right = potential_v[index(spec.node_counts, nx - 2, j, k)] / spec.spacing_m[0];
            maximum_normal_field = maximum_normal_field.max(left.abs()).max(right.abs());
            flux_v_m += (left + right) * spec.spacing_m[1] * spec.spacing_m[2];
        }
    }
    for k in 1..nz - 1 {
        for i in 1..nx - 1 {
            let lower = potential_v[index(spec.node_counts, i, 1, k)] / spec.spacing_m[1];
            let upper = potential_v[index(spec.node_counts, i, ny - 2, k)] / spec.spacing_m[1];
            maximum_normal_field = maximum_normal_field.max(lower.abs()).max(upper.abs());
            flux_v_m += (lower + upper) * spec.spacing_m[0] * spec.spacing_m[2];
        }
    }
    for j in 1..ny - 1 {
        for i in 1..nx - 1 {
            let back = potential_v[index(spec.node_counts, i, j, 1)] / spec.spacing_m[2];
            let front = potential_v[index(spec.node_counts, i, j, nz - 2)] / spec.spacing_m[2];
            maximum_normal_field = maximum_normal_field.max(back.abs()).max(front.abs());
            flux_v_m += (back + front) * spec.spacing_m[0] * spec.spacing_m[1];
        }
    }
    (
        boundary_potential,
        maximum_normal_field,
        VACUUM_PERMITTIVITY_F_PER_M * flux_v_m,
    )
}

fn metadata() -> ElectrostaticPicMeshMetadataV1 {
    ElectrostaticPicMeshMetadataV1 {
        contract_version: ELECTROSTATIC_PIC_CIC_DIRICHLET_V1,
        precision: "float64",
        boundary_condition: "homogeneous_dirichlet_grounded_rectangular_box",
        charge_deposition: "nodal_trilinear_cloud_in_cell_complete_interior_stencil",
        field_gather: "matched_nodal_trilinear_cloud_in_cell",
        field_gradient: "second_order_centered_difference_on_interior_nodes",
        poisson_operator: "second_order_seven_point_negative_laplacian",
        poisson_solver:
            "geometric_multigrid_v_cycle_full_weighting_trilinear_prolongation_weighted_jacobi",
        cic_upper_support_tie_policy:
            "closed_upper_support_endpoint_uses_lower_cell_with_fraction_one",
    }
}

/// Execute one internal FP64 deposit/solve/field/gather mesh operation.
pub fn run_electrostatic_pic_mesh_cpu_v1(
    spec: ElectrostaticPicMeshSpecV1,
    positions_m: &[[f64; 3]],
    weights: &[f64],
    base_charge_c: f64,
    poisson_config: ElectrostaticPicPoissonConfigV1,
) -> Result<ElectrostaticPicMeshOutcomeV1, SimulationError> {
    let charge_density =
        deposit_electrostatic_pic_cic_cpu_v1(spec, positions_m, weights, base_charge_c)?;
    let represented_charge_c = represented_charge(weights, base_charge_c)?;
    let deposited_charge_c = sum_grid(&charge_density)? * spec.cell_volume_m3()?;
    if !deposited_charge_c.is_finite() {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC deposited charge became non-finite".to_owned(),
        ));
    }
    let solution = solve_electrostatic_pic_dirichlet_cpu_v1(spec, &charge_density, poisson_config)?;
    let electric_field = compute_electrostatic_pic_field_cpu_v1(spec, &solution.potential_v)?;
    let gathered = gather_electrostatic_pic_cic_cpu_v1(spec, &electric_field, positions_m)?;
    let (boundary_potential, maximum_normal_field, flux_charge) =
        boundary_diagnostics(spec, &solution.potential_v);
    let diagnostics = ElectrostaticPicMeshDiagnosticsV1 {
        represented_charge_c,
        deposited_charge_c,
        absolute_charge_deposition_error_c: (deposited_charge_c - represented_charge_c).abs(),
        boundary_potential_linf_v: boundary_potential,
        maximum_boundary_normal_electric_field_v_per_m: maximum_normal_field,
        gauss_flux_charge_c: flux_charge,
        gauss_flux_charge_residual_c: flux_charge - deposited_charge_c,
        poisson: solution.diagnostics,
    };
    if !diagnostics.absolute_charge_deposition_error_c.is_finite()
        || !diagnostics
            .maximum_boundary_normal_electric_field_v_per_m
            .is_finite()
        || !diagnostics.gauss_flux_charge_c.is_finite()
        || !diagnostics.gauss_flux_charge_residual_c.is_finite()
    {
        return Err(SimulationError::NumericalFailure(
            "electrostatic PIC mesh diagnostics became non-finite".to_owned(),
        ));
    }
    Ok(ElectrostaticPicMeshOutcomeV1 {
        charge_density_c_per_m3: charge_density,
        potential_v: solution.potential_v,
        electric_field_v_per_m: electric_field,
        gathered_electric_field_v_per_m: gathered,
        diagnostics,
        metadata: metadata(),
    })
}
