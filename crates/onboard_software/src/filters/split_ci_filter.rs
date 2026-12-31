use nalgebra::SMatrix;

use estimation::analysis::statistics::squared_mahalanobis_distance;

use crate::config::{
    EstimatorMatrix, EstimatorVector, GRAV_STATES, GravityMatrix, GravityVector, SC_STATES,
};
use crate::filters::filter::Filter;
use crate::filters::gravity_fusion::GravityFusion;
use crate::propagator::{GravityDynamics, StepEphemeris};

fn choose_split_weights(covariances: &[(GravityMatrix, GravityMatrix)]) -> Vec<f64> {
    let n_craft = covariances.len();
    if n_craft <= 1 {
        return vec![1.0; n_craft];
    }
    let mut w = vec![1.0 / n_craft as f64; n_craft];

    for _ in 0..100 {
        let infos: Vec<GravityMatrix> = covariances
            .iter()
            .zip(&w)
            .map(|((p_i, p_c), &wi)| {
                (p_i + p_c / wi)
                    .cholesky()
                    .expect("Not positive definite")
                    .inverse()
            })
            .collect();

        let p = (infos
            .iter()
            .fold(GravityMatrix::zeros(), |sum, info| sum + info))
        .cholesky()
        .expect("Not positive definite")
        .inverse();

        let s: Vec<f64> = (0..n_craft)
            .map(|(i)| {
                p.component_mul(&(infos[i] * covariances[i].1 * infos[i]))
                    .sum()
                    / w[i]
            })
            .collect();

        let total: f64 = s.iter().sum();
        for i in 0..n_craft {
            w[i] = (s[i] / total).max(1e-12);
        }
    }
    w
}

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
    /// The decision to not update P_ss is made
    /// P_sg: an approximation, with no guarantee for the joint covariance
    fn fuse_gravity(&self, gravity_msg: &[Self::Packet]) -> (EstimatorVector, EstimatorMatrix) {
        // Received packet is mean, p_i, p_c
        if gravity_msg.is_empty() {
            return (self.estimate(), self.covariance());
        }

        let mut packets = vec![self.gravity_packet()];
        packets.extend_from_slice(gravity_msg);

        let covariances: Vec<(GravityMatrix, GravityMatrix)> =
            packets.iter().map(|(_, pi, pc)| (*pi, *pc)).collect();
        let weights = choose_split_weights(&covariances);
        // println!(
        //     "split CI weights: {:?}, sum = {:.12}",
        //     weights,
        //     weights.iter().sum::<f64>()
        // );

        let mut info_sum = GravityMatrix::zeros();
        let mut info_mean_sum = GravityVector::zeros();
        let mut own_info = GravityMatrix::zeros();

        for (i, ((mean, p_indep, p_corr), &w)) in packets.iter().zip(&weights).enumerate() {
            let p_inflated = (1.0 / w) * p_corr + p_indep;
            let info_inflated = p_inflated
                .cholesky()
                .expect("Info is not positive definite")
                .inverse();
            if i == 0 {
                own_info = info_inflated;
            }
            info_sum += info_inflated;
            info_mean_sum += info_inflated * mean;
        }

        let p_fused = info_sum
            .cholesky()
            .expect("Info is not positive definite")
            .inverse();
        let m_fused = p_fused * info_mean_sum;
        let a = p_fused * own_info;
        // let b = p_fused * info_mean_sum;

        // let m_fused = a * own_estimate + b;

        let mut x_final = self.estimate();
        x_final
            .fixed_rows_mut::<GRAV_STATES>(SC_STATES)
            .copy_from(&m_fused);
        // self.mx = x_final;

        // let floor =
        //     GravityMatrix::from_diagonal(&p_fused.diagonal().map(|v| v * self.p_i_floor_frac));
        let mut p = self.covariance();
        let p_sg = p.fixed_view::<SC_STATES, GRAV_STATES>(0, SC_STATES) * a.transpose();
        p.fixed_view_mut::<SC_STATES, GRAV_STATES>(0, SC_STATES)
            .copy_from(&p_sg);
        p.fixed_view_mut::<GRAV_STATES, SC_STATES>(SC_STATES, 0)
            .copy_from(&p_sg.transpose());
        p.fixed_view_mut::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .copy_from(&p_fused);

        (x_final, (p + p.transpose()) * 0.5)
    }
}

impl Filter for SplitCIFilter {
    fn new(
        initial_state_guess: crate::config::EstimatorVector,
        initial_state_covariance: crate::config::EstimatorMatrix,
        process_noise: crate::config::EstimatorMatrix,
    ) -> Self {
        let mut p_correlated = EstimatorMatrix::zeros();
        p_correlated
            .fixed_view_mut::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .copy_from(
                &initial_state_covariance
                    .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES),
            );

        Self {
            mx: initial_state_guess,
            process_noise: process_noise,
            dynamics: GravityDynamics::new(),
            p_correlated: p_correlated,
            p_independent: initial_state_covariance - p_correlated,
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
        self.p_independent = phi * self.p_independent * phi.transpose();
        self.p_correlated = phi * self.p_correlated * phi.transpose() + discrete_process_noise;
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
        let ikh = i_n - kalman_gain * observation_jacobian;
        self.p_independent = (ikh) * self.p_independent * (ikh).transpose()
            + kalman_gain * r * kalman_gain.transpose();
        self.p_correlated = ikh * self.p_correlated * ikh.transpose();
        // Return the Normalized Innovation Squared (NIS)
        squared_mahalanobis_distance(innov, pzz).unwrap_or(f64::NAN)
    }
}
