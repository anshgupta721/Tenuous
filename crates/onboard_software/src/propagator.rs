use anise::prelude::*;
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};

use dynamics::forces::srp::{srp_acceleration, srp_gradient};
use dynamics::gravity::gravity::SphericalHarmonics;
use dynamics::gravity::spherical_harmonics::HarmonicCoeffs;
use dynamics::integrators::rk4::rk4;

use crate::config::{
    AugmentedVector, EST_MAT_LENGTH, EST_STATES, EstimatorMatrix, EstimatorVector, FIXED_FRAME, INER_FRAME, REF_RADIUS_SHM, SC_CS_AREA, SC_MASS, SC_REFLECTIVITY, SC_STATES, SHM_DEGREE, SHM_PARAMS, STM_LENGTH, SUN_MU, GRAV_STATES, StmTop
};

fn point_mass_acceleration(mu: f64, pos_body_fixed: SVector<f64, 3>) -> SVector<f64, 3> {
    let r = pos_body_fixed.norm();
    let common = -mu / r.powf(3.0);
    pos_body_fixed * common
}

fn stack_state_and_stm(
    x: &EstimatorVector,
    top: &StmTop,
) -> AugmentedVector {
    let mut vec = AugmentedVector::zeros();
    vec.fixed_rows_mut::<EST_STATES>(0).copy_from(x);
    vec.fixed_rows_mut::<STM_LENGTH>(EST_STATES)
        .copy_from_slice(top.as_slice());
    vec
}

fn split_state_and_stm(vec: AugmentedVector) -> (EstimatorVector, StmTop) {
    let x = vec.fixed_rows::<EST_STATES>(0).into_owned();
    let top = StmTop::from_column_slice(
        vec.fixed_rows::<STM_LENGTH>(EST_STATES).as_slice(),
    );
    (x, top)
}

pub struct GravityDynamics {
    gravity: SphericalHarmonics,
}

impl GravityDynamics {
    pub fn new() -> Self {
        Self {
            gravity: SphericalHarmonics::new(REF_RADIUS_SHM, SHM_DEGREE),
        }
    }

    fn dynamics_and_jacobian(
        &self,
        x: &EstimatorVector,
        dcm_i2b: &Matrix3<f64>,
        sun_pos_wrt_bennu: &Vector3<f64>,
        coeffs: &HarmonicCoeffs,
    ) -> (EstimatorVector, EstimatorMatrix) {
        let r = SVector::<f64, 3>::new(x[0], x[1], x[2]);
        let v = SVector::<f64, 3>::new(x[3], x[4], x[5]);
        let mu = x[6];

        let r_bf = dcm_i2b * r;

        let srp_acceleration =
            srp_acceleration(r, *sun_pos_wrt_bennu, SC_CS_AREA / SC_MASS, SC_REFLECTIVITY);
        let srp_gradient =
            srp_gradient(r, *sun_pos_wrt_bennu, SC_CS_AREA / SC_MASS, SC_REFLECTIVITY);

        let (accel, gradient) = self.gravity.acceleration_and_gradient(r_bf, mu, &coeffs);

        let sun_grav_accel_inertial = point_mass_acceleration(SUN_MU, r - sun_pos_wrt_bennu)
            - point_mass_acceleration(SUN_MU, -sun_pos_wrt_bennu);
        let d = r - sun_pos_wrt_bennu;
        let d_norm = d.norm();
        let d_hat = d / d_norm;
        let sun_gradient = (SUN_MU / (d_norm * d_norm * d_norm))
            * (3.0 * d_hat * d_hat.transpose() - Matrix3::<f64>::identity());

        let grav_inertial: nalgebra::Matrix<
            f64,
            nalgebra::Const<3>,
            nalgebra::Const<1>,
            nalgebra::ArrayStorage<f64, 3, 1>,
        > = dcm_i2b.transpose() * accel;
        let accel_inertial = grav_inertial + sun_grav_accel_inertial + srp_acceleration;
        let da_dmu = grav_inertial / mu;

        let gradient_inertial: SMatrix<f64, 3, 3> =
            dcm_i2b.transpose() * gradient * dcm_i2b + srp_gradient + sun_gradient;
        let accel_partials = self.gravity.acceleration_partials::<SHM_PARAMS>(r_bf, mu);

        // Build vector of r_dot, v_dot, mu_dot, coeffs_dot
        let mut derivative = EstimatorVector::zeros();
        derivative.fixed_rows_mut::<3>(0).copy_from(&v);
        derivative.fixed_rows_mut::<3>(3).copy_from(&accel_inertial);

        //  [dv/dr, dv/dv, dv/dmu, dv/d(Cnm, Snm)]

        let mut jacobian = SMatrix::<f64, EST_STATES, EST_STATES>::zeros();
        // identity matrix for mapping position_dot to velocity
        jacobian
            .fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&SMatrix::<f64, 3, 3>::identity());
        // Mapping accelerations onto position
        jacobian
            .fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&gradient_inertial);
        jacobian.fixed_view_mut::<3, 1>(3, 6).copy_from(&da_dmu);
        jacobian
            .fixed_view_mut::<3, SHM_PARAMS>(3, SC_STATES + 1)
            .copy_from(&(dcm_i2b.transpose() * accel_partials));

        // [[0, 0, 0, 0, 0, 0]
        // ]]

        (derivative, jacobian)
    }

    pub fn augmented_dynamics(
        &self,
        vec: AugmentedVector,
        dcm_i2b: &Matrix3<f64>,
        sun_pos: &Vector3<f64>,
        coeffs: &HarmonicCoeffs,
    ) -> AugmentedVector {
        let (x, top) = split_state_and_stm(vec);
        let (x_dot, jac) = self.dynamics_and_jacobian(&x, dcm_i2b, sun_pos, coeffs);

        let mut top_dot: StmTop = jac.fixed_view::<SC_STATES, SC_STATES>(0, 0) * top;
        let mut grav_cols = top_dot.fixed_columns_mut::<GRAV_STATES>(SC_STATES);
        grav_cols += jac.fixed_view::<SC_STATES, GRAV_STATES>(0, SC_STATES);

        stack_state_and_stm(&x_dot, &top_dot)
    }

    pub fn propagate(
        &self,
        x0: &EstimatorVector,
        ephemeris: &StepEphemeris,
    ) -> (EstimatorVector, EstimatorMatrix) {
        let coeffs = HarmonicCoeffs::from_parameters(SHM_DEGREE, &x0.as_slice()[SC_STATES + 1..]);

        let vec0 = stack_state_and_stm(x0, &StmTop::identity());
        let f = |t: f64, vec: AugmentedVector| {
            let k = ephemeris.stage(t);
            self.augmented_dynamics(vec, &ephemeris.r_i2b[k], &ephemeris.sun_pos[k], &coeffs)
        };
        let (x, top) = split_state_and_stm(rk4(&f, 0.0, ephemeris.dt, vec0));
        let mut phi = EstimatorMatrix::identity();
        phi.fixed_rows_mut::<SC_STATES>(0).copy_from(&top);
        (x, phi)
    }
}

#[derive(Clone)]
pub struct StepEphemeris {
    pub dt: f64,
    pub r_i2b: [Matrix3<f64>; 3], // inertial -> body-fixed at t, t + dt/2, t + dt
    pub sun_pos: [Vector3<f64>; 3], // Bennu-centered, meters
}

impl StepEphemeris {
    pub fn stage(&self, t_local: f64) -> usize {
        if t_local <= 1e-9 {
            0
        } else if t_local >= self.dt - 1e-9 {
            2
        } else {
            1
        }
    }
}
