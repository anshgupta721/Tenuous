use nalgebra::{SMatrix, SVector};

use crate::config::{EstimatorMatrix, EstimatorVector};
use crate::filters::filter::Filter;
use crate::measurements::MeasurementModel;
use crate::propagator::{GravityDynamics, StepEphemeris};

// MeanEstimate = [x, y, z, vx, vy, vz, theta]
// theta = [mu, c20, c21, s21, c22, s22..]
pub struct BaseEKF {
    mx: EstimatorVector,
    px: EstimatorMatrix,
    process_noise: EstimatorMatrix,
    dynamics: GravityDynamics,
}

impl BaseEKF {
    fn process_noise_jacobian(&self) -> EstimatorMatrix {
        //  [1 0 0]
        //  [0 1 0]  *  dt (process noise scaled by dt)
        //  [0 0 1]

        let mut fw = EstimatorMatrix::zeros();
        fw.fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&SMatrix::<f64, 3, 3>::identity());
        fw
    }
}

impl Filter for BaseEKF {
    fn new(
        initial_state_guess: EstimatorVector,
        initial_state_covariance: EstimatorMatrix,
        process_noise: EstimatorMatrix,
    ) -> Self {
        BaseEKF {
            mx: initial_state_guess,
            px: initial_state_covariance,
            process_noise: process_noise,
            dynamics: GravityDynamics::new(),
        }
    }

    #[inline]
    fn predict(&mut self, dt: f64, ephemeris: &StepEphemeris) {
        // Propagate mean estimate and state transition matrix forward using gravity dynamics
        let (mx_next, phi) = self.dynamics.propagate(&self.mx, ephemeris);
        let noise_jacobian = self.process_noise_jacobian();
        let discrete_process_noise =
            noise_jacobian * self.process_noise * noise_jacobian.transpose() * dt; // Potentially upgrade to rk4
        self.mx = mx_next;
        let p = phi * self.px * phi.transpose() + discrete_process_noise;
        self.px = (p + p.transpose()) * 0.5;
    }

    #[inline]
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
        let pxz = self.px * observation_jacobian.transpose(); // n * m matrix
        let pzz = observation_jacobian * self.px * observation_jacobian.transpose() + r; // R should eventually change to noise jacobian when noise isn't additive
        let innovation_cholesky = pzz
            .cholesky()
            .expect("Innovation covariance is not positive definite");
        let solved_innov = innovation_cholesky.solve(&innov);
        let nis = innov.dot(&solved_innov);
        let solved_pxz = innovation_cholesky.solve(&pxz.transpose());
        let kalman_gain = solved_pxz.transpose();

        self.mx = self.mx + kalman_gain * (z - mz);
        // self.px = self.px - pxz * kalman_gain.transpose() - kalman_gain * pxz.transpose()
        //     + kalman_gain * pzz * kalman_gain.transpose();
        let i_n = EstimatorMatrix::identity();
        // Joseph form update
        let ikh = i_n - kalman_gain * observation_jacobian;
        let p = ikh * self.px * ikh.transpose() + kalman_gain * r * kalman_gain.transpose();
        self.px = (p + p.transpose()) * 0.5;
        // Return the Normalized Innovation Squared (NIS)
        nis
    }

    #[inline]
    fn set_estimate(&mut self, x: EstimatorVector) {
        self.mx = x;
    }

    #[inline]
    fn set_covariance(&mut self, p: EstimatorMatrix) {
        self.px = p;
    }

    #[inline]
    fn estimate(&self) -> EstimatorVector {
        self.mx
    }

    #[inline]
    fn covariance(&self) -> EstimatorMatrix {
        self.px
    }
}
