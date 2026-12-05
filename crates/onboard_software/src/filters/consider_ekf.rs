use nalgebra::{SMatrix, SVector};

use anise::prelude::*;

use estimation::analysis::statistics::squared_mahalanobis_distance;

use crate::config::{EstimatorMatrix, EstimatorVector, EST_STATES, SC_STATES};
use crate::filters::filter::Filter;
use crate::measurements::MeasurementModel;
use crate::propagator::GravityDynamics;

// MeanEstimate = [x, y, z, vx, vy, vz, theta]
// theta = [mu, c20, c21, s21, c22, s22..]
pub struct ConsiderEKF {
    mx: EstimatorVector,
    px: EstimatorMatrix,
    process_noise: EstimatorMatrix,
    dynamics: GravityDynamics,
}

impl ConsiderEKF {
    fn process_noise_jacobian(&self) -> EstimatorMatrix {
        //  [1 0 0]
        //  [0 1 0]  *  dt (process noise scaled by dt)
        //  [0 0 1]

        let mut fw = EstimatorMatrix::zeros();
        fw.fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&SMatrix::<f64, 3, 3>::identity());
        fw
    }

    fn mask_consider<const M: usize>(mut kalman_gain: SMatrix<f64, EST_STATES, M>) -> SMatrix<f64, EST_STATES, M>{
        kalman_gain.rows_range_mut(SC_STATES..).fill(0.0);
        kalman_gain
    }
}

impl Filter for ConsiderEKF {
    fn new(
        initial_state_guess: EstimatorVector,
        initial_state_covariance: EstimatorMatrix,
        process_noise: EstimatorMatrix,
    ) -> Self {
        ConsiderEKF {
            mx: initial_state_guess,
            px: initial_state_covariance,
            process_noise: process_noise,
            dynamics: GravityDynamics::new(),
        }
    }

    fn predict(&mut self, epoch: Epoch, dt: f64, almanac: &Almanac) {
        // Propagate mean estimate and state transition matrix forward using gravity dynamics
        let (mx_next, phi) = self.dynamics.propagate(&self.mx, epoch, dt, almanac);
        let noise_jacobian = self.process_noise_jacobian();
        let discrete_process_noise =
            noise_jacobian * self.process_noise * noise_jacobian.transpose() * dt; // Potentially upgrade to rk4
        self.mx = mx_next;
        self.px = phi * self.px * phi.transpose() + discrete_process_noise;
    }

    fn update<const M: usize, Meas: MeasurementModel<M>>(
        &mut self,
        meas_model: &Meas,
        z: &SVector<f64, M>,
    ) -> f64 {
        // mean estimate transformed from state domain into measurement domain
        let mz = meas_model.predict(&self.mx);
        let innov = z - mz;
        // H_x calculated from measurement model
        let observation_jacobian = meas_model.jacobian(&self.mx);
        // Measurement noise matrix assigned
        let r = meas_model.noise(&self.mx);
        // Cross covariance calculated: P_{xz,k}^- = P_{xx,k}^i * H_x^T
        let pxz = self.px * observation_jacobian.transpose(); // m x n matrix
        let pzz = observation_jacobian * self.px * observation_jacobian.transpose() + r; // R should eventually change to noise jacobian when noise isn't additive
        let kalman_gain = pxz * pzz.try_inverse().expect("P_zz is singular");
        let masked_kalman_gain = Self::mask_consider(kalman_gain);
        
        self.mx = self.mx + masked_kalman_gain * innov;
        // self.px = self.px - pxz * kalman_gain.transpose() - kalman_gain * pxz.transpose()
        //     + kalman_gain * pzz * kalman_gain.transpose();
        let i_n = EstimatorMatrix::identity();
        // Joseph form update
        let ikh = i_n - masked_kalman_gain * observation_jacobian;
        self.px = ikh
            * self.px
            * ikh.transpose()
            + kalman_gain * r * kalman_gain.transpose();
        // Return the Normalized Innovation Squared (NIS)
        squared_mahalanobis_distance(innov, pzz).unwrap_or(f64::NAN)
    }

    fn set_estimate(&mut self, x: EstimatorVector) {
        self.mx = x;
    }

    fn set_covariance(&mut self, p: EstimatorMatrix) {
        self.px = p;
    }

    fn estimate(&self) -> EstimatorVector {
        self.mx
    }

    fn covariance(&self) -> EstimatorMatrix {
        self.px
    }
}
