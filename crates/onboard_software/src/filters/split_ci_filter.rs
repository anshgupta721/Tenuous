use nalgebra::SMatrix;

use estimation::analysis::statistics::squared_mahalanobis_distance;

use crate::config::{
    EstimatorMatrix, EstimatorVector, GRAV_STATES, GravityMatrix, GravityVector, SC_STATES,
};
use crate::filters::ci_filter::choose_weights;
use crate::filters::filter::Filter;
use crate::filters::gravity_fusion::GravityFusion;
use crate::propagator::{GravityDynamics, StepEphemeris};

pub struct SplitCIFilter {
    mx: EstimatorVector,
    process_noise: EstimatorMatrix,
    dynamics: GravityDynamics,
    p_correlated: EstimatorMatrix,
    p_independent: EstimatorMatrix,
    p_i_floor_frac: f64,
}

impl SplitCIFilter {
    fn process_noise_jacobian(&self) -> EstimatorMatrix {
        //  [1 0 0]
        //  [0 1 0]  *  dt (process noise scaled by dt)
        //  [0 0 1]

        let mut fw = EstimatorMatrix::zeros();
        fw.fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&SMatrix::<f64, 3, 3>::identity());
        fw
    }

    pub fn set_ind_floor_frac(mut self, frac: f64) -> Self {
        self.p_i_floor_frac = frac;
        self
    }
}

impl GravityFusion for SplitCIFilter {
    // (Vector, Independent, Correlated)
    type Packet = (GravityVector, GravityMatrix, GravityMatrix);

    fn gravity_estimate(&self) -> GravityVector {
        self.mx.fixed_rows::<GRAV_STATES>(SC_STATES).into()
    }

    fn gravity_covariance(&self) -> GravityMatrix {
        self.covariance()
            .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .into()
    }

    fn gravity_packet(&self) -> Self::Packet {
        let p_independent: GravityMatrix = self
            .p_independent
            .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .into();
        let p_correlated: GravityMatrix = self
            .p_correlated
            .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .into();
        (self.gravity_estimate(), p_independent, p_correlated)
    }

    /// Replace the gravity block and correct the rest of the state consistently.
    fn fuse_gravity(&self, gravity_msg: &[Self::Packet]) -> (EstimatorVector, EstimatorMatrix) {
        // Received packet is mean, p_i, p_c
        if gravity_msg.is_empty() {
            return(self.estimate(), self.covariance());
        }
        
        let own: (_, _, _) = self.gravity_packet();
        let own_pi = own.1;
        let own_pc = own.2;
        let own_info = (own_pi + own_pc).try_inverse().unwrap();

        let mut infos: Vec<GravityMatrix> = Vec::with_capacity(gravity_msg.len() + 1);
        infos.push(own_info);
        infos.extend(
            gravity_msg
                .iter()
                .map(|(_, p_i, p_c)| (p_i + p_c).try_inverse().unwrap()),
        );

        let weights = choose_weights(&infos);
        let own_info_weighted = (own_pi + (1.0 / weights[0]) * own_pc)
            .try_inverse()
            .unwrap();
        let mut info_sum = own_info_weighted;
        let mut info_mean_sum = own_info_weighted * own.0;

        for ((mean, p_indep, p_corr), &w) in gravity_msg.iter().zip(&weights[1..]) {
            if w < 1e-12 {
                continue;
            }
            let p_inflated = (1.0 / w) * p_corr + p_indep;
            let info_inflated = p_inflated.try_inverse().unwrap();
            info_sum += info_inflated;
            info_mean_sum += info_inflated * mean;
        }

        let p_fused = info_sum.try_inverse().unwrap();
        let m_fused = p_fused * info_mean_sum;

        let mut x_final = self.estimate();
        x_final
            .fixed_rows_mut::<GRAV_STATES>(SC_STATES)
            .copy_from(&m_fused);
        // self.mx = x_final;

        let floor =
            GravityMatrix::from_diagonal(&p_fused.diagonal().map(|v| v * self.p_i_floor_frac));
        // self.p_independent
        //     .fixed_view_mut::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
        //     .copy_from(&floor);

        // self.p_correlated
        //     .fixed_view_mut::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
        //     .copy_from(&(p_fused - floor));

        (x_final, self.covariance())
    }
}

impl Filter for SplitCIFilter {
    fn new(
        initial_state_guess: crate::config::EstimatorVector,
        initial_state_covariance: crate::config::EstimatorMatrix,
        process_noise: crate::config::EstimatorMatrix,
    ) -> Self {
        Self {
            mx: initial_state_guess,
            process_noise: process_noise,
            dynamics: GravityDynamics::new(),
            p_correlated: EstimatorMatrix::zeros(),
            p_independent: initial_state_covariance,
            p_i_floor_frac: 1e-6,
        }
    }

    fn estimate(&self) -> EstimatorVector {
        self.mx
    }

    fn covariance(&self) -> EstimatorMatrix {
        self.p_correlated + self.p_independent
    }

    fn set_estimate(&mut self, x: EstimatorVector) {
        self.mx = x;
    }

    fn set_covariance(&mut self, p: EstimatorMatrix) {
        self.p_independent = p;
        self.p_correlated = EstimatorMatrix::zeros();
    }

    fn predict(&mut self, dt: f64, ephemeris: &StepEphemeris) {
        // Propagate mean estimate and state transition matrix forward using gravity dynamics
        let (mx_next, phi) = self.dynamics.propagate(&self.mx, ephemeris);
        let noise_jacobian = self.process_noise_jacobian();
        let discrete_process_noise =
            noise_jacobian * self.process_noise * noise_jacobian.transpose() * dt; // Potentially upgrade to rk4
        self.mx = mx_next;
        self.p_independent = phi * self.p_independent * phi.transpose() + discrete_process_noise;
        self.p_correlated = phi * self.p_correlated * phi.transpose();
    }

    fn update<const M: usize, Meas: crate::measurements::MeasurementModel<M>>(
        &mut self,
        meas_model: &Meas,
        z: &nalgebra::SVector<f64, M>,
    ) -> f64 {
        // mean estimate transformed from state domain into measurement domain
        let mz = meas_model.predict(&self.mx);
        let innov = z - mz;
        // H_x calculated from measurement model
        let observation_jacobian = meas_model.jacobian(&self.mx);
        // Measurement noise matrix assigned
        let r = meas_model.noise(&self.mx);
        // Cross covariance calculated: P_{xz,k}^- = P_{xx,k}^i * H_x^T
        let p = self.covariance();
        let pxz = p * observation_jacobian.transpose(); // m x n matrix
        let pzz = observation_jacobian * p * observation_jacobian.transpose() + r; // R should eventually change to noise jacobian when noise isn't additive
        let kalman_gain = pxz * pzz.try_inverse().expect("P_zz is singular");
        self.mx = self.mx + kalman_gain * innov;
        // self.px = self.px - pxz * kalman_gain.transpose() - kalman_gain * pxz.transpose()
        //     + kalman_gain * pzz * kalman_gain.transpose();
        let i_n = EstimatorMatrix::identity();
        // Joseph form update
        let a = i_n - kalman_gain * observation_jacobian;
        self.p_independent =
            (a) * self.p_independent * (a).transpose() + kalman_gain * r * kalman_gain.transpose();
        self.p_correlated = a * self.p_correlated * a.transpose();
        // Return the Normalized Innovation Squared (NIS)
        squared_mahalanobis_distance(innov, pzz).unwrap_or(f64::NAN)
    }
}
