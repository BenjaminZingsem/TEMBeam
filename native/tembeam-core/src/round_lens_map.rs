//! Third- and fifth-order differential algebra for smooth, static round-lens transfer.
//! The ray parameter is z, not time. This is separate from the event-aware
//! particle pushers and cannot represent stops, time dependence or reversals.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::ops::{Add, Mul, Sub};

const CUBIC: usize = 35;
const MAX: usize = 126; // total degree <= 5 in four variables

// Graded order: 1, x, y, u, v, xx, xy, ... . Store ordinary Taylor
// coefficients (including the factorial divisor), never raw derivatives.
const fn powers() -> [[u8; 4]; MAX] {
    let mut result = [[0; 4]; MAX];
    let mut k = 0;
    let mut d = 0;
    while d <= 5 {
        let mut i = 0;
        while i <= d {
            let mut j = 0;
            while j <= i {
                let mut l = 0;
                while l <= j {
                    result[k] = [d - i, i - j, j - l, l];
                    k += 1;
                    l += 1;
                }
                j += 1;
            }
            i += 1;
        }
        d += 1;
    }
    result
}

const POWERS: [[u8; 4]; MAX] = powers();

// Precompute a sparse multiplication table instead of evaluating 126² pairs.
const fn products() -> [(usize, usize, usize); 1287] {
    let mut result = [(0, 0, 0); 1287];
    let mut n = 0;
    let mut k = 0;
    while k < MAX {
        let mut i = 0;
        while i <= k {
            let mut j = 0;
            while j <= k {
                let mut a = 0;
                while a < 4 && POWERS[i][a] + POWERS[j][a] == POWERS[k][a] {
                    a += 1;
                }
                if a == 4 {
                    result[n] = (i, j, k);
                    n += 1;
                }
                j += 1;
            }
            i += 1;
        }
        k += 1;
    }
    assert!(n == 1287);
    result
}
const PRODUCTS: [(usize, usize, usize); 1287] = products();

#[derive(Copy, Clone)]
struct Jet<const N: usize>([f64; N]);

impl<const N: usize> Add for Jet<N> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Jet(std::array::from_fn(|i| self.0[i] + b.0[i]))
    }
}
impl<const N: usize> Sub for Jet<N> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Jet(std::array::from_fn(|i| self.0[i] - b.0[i]))
    }
}
impl<const N: usize> Mul for Jet<N> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let mut result = [0.; N];
        let end = if N == CUBIC { 165 } else { 1287 };
        for &(i, j, k) in &PRODUCTS[..end] {
            result[k] += self.0[i] * b.0[j];
        }
        Jet(result)
    }
}
impl<const N: usize> Mul<f64> for Jet<N> {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Jet(self.0.map(|x| x * b))
    }
}

trait RayValue:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Mul<f64, Output = Self>
{
    fn constant(x: f64) -> Self;
    fn root(self) -> Self;
    fn bound(self) -> f64;
}
impl RayValue for f64 {
    fn constant(x: f64) -> Self {
        x
    }
    fn root(self) -> Self {
        self.sqrt()
    }
    fn bound(self) -> f64 {
        self.abs()
    }
}
impl<const N: usize> RayValue for Jet<N> {
    fn constant(x: f64) -> Self {
        let mut v = [0.; N];
        v[0] = x;
        Jet(v)
    }
    fn root(self) -> Self {
        // sqrt(a + b) with a constant and b nilpotent above the retained order.
        let a = self.0[0];
        let h = (self - Jet::constant(a)) * (1.0 / a);
        let h2 = h * h;
        let mut y = Self::constant(1.) + h * 0.5 + h2 * (h * 0.0625 - Self::constant(0.125));
        if N == MAX {
            y = y + h2 * h2 * (h * (7. / 256.) - Self::constant(5. / 128.));
        }
        y * a.sqrt()
    }
    fn bound(self) -> f64 {
        // Bounds the represented polynomial on the unit box; does not
        // bound the omitted terms or the path between integration stages.
        self.0.iter().map(|x| x.abs()).sum()
    }
}

// For the normalized unit box, bound the absolute contribution of all
// omitted powers at each RK stage. This is a Taylor model estimate in
// ordinary FP64, not outward-rounded interval arithmetic or a bound on
// the continuous orbit, the field law or RK discretization error.
#[derive(Copy, Clone)]
struct Guard<const N: usize> {
    poly: Jet<N>,
    tail: f64,
}

impl<const N: usize> Guard<N> {
    fn norms(poly: Jet<N>) -> [f64; 6] {
        let edges = [0, 1, 5, 15, 35, 70, 126];
        let mut result = [0.; 6];
        for i in 0..if N == CUBIC { 4 } else { 6 } {
            result[i] = poly.0[edges[i]..edges[i + 1]].iter().map(|x| x.abs()).sum();
        }
        result
    }

    fn from_jet(poly: Jet<N>) -> Self {
        Self { poly, tail: 0. }
    }
}

impl<const N: usize> Add for Guard<N> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self {
            poly: self.poly + b.poly,
            tail: self.tail + b.tail,
        }
    }
}
impl<const N: usize> Sub for Guard<N> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self {
            poly: self.poly - b.poly,
            tail: self.tail + b.tail,
        }
    }
}
impl<const N: usize> Mul<f64> for Guard<N> {
    type Output = Self;
    fn mul(self, b: f64) -> Self {
        Self {
            poly: self.poly * b,
            tail: self.tail * b.abs(),
        }
    }
}
impl<const N: usize> Mul for Guard<N> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let a_norm = Self::norms(self.poly);
        let b_norm = Self::norms(b.poly);
        let degree = if N == CUBIC { 3 } else { 5 };
        let mut tail =
            self.tail * (b_norm.iter().sum::<f64>() + b.tail) + b.tail * a_norm.iter().sum::<f64>();
        let mut omitted = 0.;
        for i in 1..=degree {
            omitted += b_norm[degree + 1 - i];
            tail += a_norm[i] * omitted;
        }
        Self {
            poly: self.poly * b.poly,
            tail,
        }
    }
}

impl<const N: usize> RayValue for Guard<N> {
    fn constant(x: f64) -> Self {
        Self::from_jet(Jet::constant(x))
    }
    fn root(self) -> Self {
        // Only called on A = 1 + u² + v². For polynomial P representing
        // sqrt(A), the error is (A - P²)/(sqrt(A) + P), with sqrt(A) >= 1.
        let mut p = Self::from_jet(self.poly.root());
        let lower = 1. + p.poly.0[0] - p.poly.0[1..].iter().map(|x| x.abs()).sum::<f64>();
        p.tail = if lower > 0. {
            (self - p * p).bound() / lower
        } else {
            f64::INFINITY
        };
        p
    }
    fn bound(self) -> f64 {
        self.poly.bound() + self.tail
    }
}

type State<T> = [T; 4];
// Interleaved q/p times axial and radial/r coefficients of 1, r², …, r⁸.
type Field = [f64; 10];

fn check<T: RayValue>(q: State<T>, radius: f64, slope: f64) -> Result<(), &'static str> {
    let [x, y, u, v] = q.map(|a| a.bound());
    if !(x.hypot(y) <= radius && u.hypot(v) <= slope) {
        return Err("nonfinite state or sampled radius/slope outside the declared domain; reduce the bundle or check the optics");
    }
    Ok(())
}

#[inline(always)]
fn rhs<T: RayValue, const DEG: usize>(q: State<T>, field: &Field) -> State<T> {
    let [x, y, u, v] = q;
    let r2 = x * x + y * y;
    let mut bz = T::constant(field[2 * DEG - 2]) + r2 * field[2 * DEG];
    let mut radial = T::constant(field[2 * DEG - 1]) + r2 * field[2 * DEG + 1];
    for j in (0..DEG - 1).rev() {
        bz = T::constant(field[2 * j]) + r2 * bz;
        radial = T::constant(field[2 * j + 1]) + r2 * radial;
    }
    let bx = x * radial;
    let by = y * radial;
    let g = (T::constant(1.) + u * u + v * v).root();
    // Differentiate u = px/pz and v = py/pz with pz positive. Retain
    // the longitudinal Lorentz force even when transverse slopes are small.
    let fz = u * by - v * bx;
    [u, v, (v * bz - by - u * fz) * g, (bx - u * bz - v * fz) * g]
}

fn integrate<T: RayValue, const DEG: usize>(
    mut q: State<T>,
    fields: &[Field],
    h: f64,
    radius: f64,
    slope: f64,
) -> Result<State<T>, &'static str> {
    check(q, radius, slope)?;
    for group in fields.windows(3).step_by(2) {
        let stage = |k: State<T>, s: f64| -> Result<State<T>, &'static str> {
            let at = std::array::from_fn(|i| q[i] + k[i] * s);
            check(at, radius, slope)?;
            Ok(at)
        };
        let a = rhs::<T, DEG>(q, &group[0]);
        let b = rhs::<T, DEG>(stage(a, 0.5 * h)?, &group[1]);
        let c = rhs::<T, DEG>(stage(b, 0.5 * h)?, &group[1]);
        let d = rhs::<T, DEG>(stage(c, h)?, &group[2]);
        q = std::array::from_fn(|i| q[i] + (a[i] + (b[i] + c[i]) * 2. + d[i]) * (h / 6.));
        check(q, radius, slope)?;
    }
    Ok(q)
}

type Propagator<T> = fn(State<T>, &[Field], f64, f64, f64) -> Result<State<T>, &'static str>;

fn select<T: RayValue>(fields: &[Field]) -> Propagator<T> {
    let active = |j| fields.iter().any(|b| b[j] != 0. || b[j + 1] != 0.);
    if active(8) {
        integrate::<T, 4>
    } else if active(6) {
        integrate::<T, 3>
    } else if active(4) {
        integrate::<T, 2>
    } else {
        integrate::<T, 1>
    }
}

fn validate(fields: &[Field], h: f64, radius: f64, slope: f64) -> PyResult<()> {
    if fields.len() < 3
        || fields.len() % 2 == 0
        || !fields.iter().flatten().all(|x| x.is_finite())
        || ![h, radius, slope].iter().all(|x| x.is_finite() && *x > 0.)
        || 0.5 * h == 0.
    {
        return Err(PyValueError::new_err("invalid midpoint lattice or bounds"));
    }
    Ok(())
}

#[pyfunction]
fn _round_lens_map_v2(
    py: Python<'_>,
    fields: Vec<Field>,
    h: f64,
    radius: f64,
    slope: f64,
    chief: State<f64>,
    widths: State<f64>,
    order: usize,
) -> PyResult<(Vec<[u8; 4]>, Vec<Vec<f64>>, bool)> {
    validate(&fields, h, radius, slope)?;
    if !widths.iter().all(|x| x.is_finite() && *x > 0.) {
        return Err(PyValueError::new_err(
            "expected positive finite expansion widths",
        ));
    }
    let solve = match order {
        3 => coefficients::<CUBIC>,
        5 => coefficients::<MAX>,
        _ => return Err(PyValueError::new_err("map order must be three or five")),
    };
    py.allow_threads(|| solve(&fields, h, radius, slope, chief, widths))
        .map_err(PyValueError::new_err)
}

fn coefficients<const N: usize>(
    fields: &[Field],
    h: f64,
    radius: f64,
    slope: f64,
    chief: State<f64>,
    widths: State<f64>,
) -> Result<(Vec<[u8; 4]>, Vec<Vec<f64>>, bool), &'static str> {
    let initial = std::array::from_fn(|i| {
        let mut term = Jet::<N>::constant(chief[i]);
        term.0[1 + i] = widths[i];
        term
    });
    // Keep headroom for floating point effects. When the enclosure grows
    // too wide, the smaller retained polynomial may still be useful, but
    // the caller must check each requested trajectory directly.
    let guarded = select(fields)(
        initial.map(Guard::from_jet),
        fields,
        h,
        0.95 * radius,
        0.95 * slope,
    );
    let (map, direct_required) = match guarded {
        Ok(q) => (q.map(|x| x.poly), false),
        Err(_) => (select(fields)(initial, fields, h, radius, slope)?, true),
    };
    Ok((
        POWERS[..N].to_vec(),
        map.iter().map(|j| j.0.to_vec()).collect(),
        direct_required,
    ))
}

#[pyfunction]
fn _round_lens_direct_v1(
    py: Python<'_>,
    fields: Vec<Field>,
    h: f64,
    radius: f64,
    slope: f64,
    rays: Vec<State<f64>>,
) -> PyResult<Vec<State<f64>>> {
    validate(&fields, h, radius, slope)?;
    py.allow_threads(|| {
        let run = select::<f64>(&fields);
        rays.into_iter()
            .map(|q| run(q, &fields, h, radius, slope))
            .collect::<Result<Vec<_>, _>>()
    })
    .map_err(PyValueError::new_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_round_lens_map_v2, module)?)?;
    module.add_function(wrap_pyfunction!(_round_lens_direct_v1, module)?)?;
    Ok(())
}
