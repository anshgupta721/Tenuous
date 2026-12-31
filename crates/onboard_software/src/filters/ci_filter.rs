use crate::config::{
    EstimatorMatrix, EstimatorVector, GRAV_STATES, GravityMatrix, GravityVector, SC_STATES,
};
use crate::filters::filter::Filter;
use crate::filters::gravity_fusion::GravityFusion;
use crate::propagator::StepEphemeris;

const CI_MAX_ITERS: usize = 100;

pub fn choose_weights(infos: &[GravityMatrix]) -> Vec<f64> {
    let n_craft = infos.len();
    if n_craft <= 1 {
        return vec![1.0; n_craft];
    }

    let mut w = vec![1.0 / n_craft as f64; n_craft];
    for _ in 0..CI_MAX_ITERS {
        let mut info_w = GravityMatrix::zeros();
        for i in 0..n_craft {
            info_w += infos[i] * w[i];
        }
        // inverse of cholesky decomposition
        let p = info_w
            .cholesky()
            .expect("fused information matrix not positive definite")
            .inverse();

        for i in 0..n_craft {
            w[i] *= p.component_mul(&infos[i]).sum() / GRAV_STATES as f64;
        }
    }
    w
}

pub struct CIFilter<F: Filter> {
    filter: F,
}

impl<F: Filter> GravityFusion for CIFilter<F> {
    type Packet = (GravityVector, GravityMatrix);

    fn gravity_estimate(&self) -> GravityVector {
        self.filter
            .estimate()
            .fixed_rows::<GRAV_STATES>(SC_STATES)
            .into()
    }

    fn gravity_covariance(&self) -> GravityMatrix {
        self.filter
            .covariance()
            .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .into()
    }

    fn gravity_packet(&self) -> Self::Packet {
        (
            self.gravity_estimate(),
            self.gravity_covariance()
                .cholesky()
                .expect("covariance is not positive definite")
                .inverse(),
        )
    }

    /// Replace the gravity block and correct the rest of the state consistently.
    /// The decision to not update P_ss is made
    /// P_sg: an approximation, with no guarantee for the joint covariance
    fn fuse_gravity(&self, gravity_msg: &[Self::Packet]) -> (EstimatorVector, EstimatorMatrix) {
        let own_info = self
            .gravity_covariance()
            .cholesky()
            .expect("Gravity covariance not positive definite")
            .inverse();

        let mut infos: Vec<GravityMatrix> = Vec::with_capacity(gravity_msg.len() + 1);
        infos.push(own_info);
        infos.extend(gravity_msg.iter().map(|(_, info)| *info));

        let weights = choose_weights(&infos);
        // println!(
        //     "CI weights: {:?}, sum = {:.12}",
        //     weights,
        //     weights.iter().sum::<f64>()
        // );
        let own_w_info = weights[0] * own_info;

        let mut info_sum = own_w_info;
        let mut info_mean_sum = GravityVector::zeros();

        for ((mean, info), w) in gravity_msg.iter().zip(&weights[1..]) {
            let w_info = *w * info;
            info_sum += w_info;
            info_mean_sum += w_info * mean;
        }
        let fused_p_gravity = info_sum
            .cholesky()
            .expect("Information sum is not positive definite")
            .inverse();
        let a = fused_p_gravity * weights[0] * own_info;
        let b = fused_p_gravity * info_mean_sum;

        let m_fused = a * self.gravity_estimate() + b;

        let mut x_final = self.filter.estimate();
        x_final
            .fixed_rows_mut::<GRAV_STATES>(SC_STATES)
            .copy_from(&m_fused);

        let covariance = self.filter.covariance();
        let p_sg_star_upper = covariance.fixed_view::<SC_STATES, GRAV_STATES>(0, SC_STATES);
        let p_sg_star_lower = covariance.fixed_view::<GRAV_STATES, SC_STATES>(SC_STATES, 0);
        let p_sg_dagger_upper = p_sg_star_upper * a.transpose();
        let p_sg_dagger_lower = a * p_sg_star_lower;

        let mut p_final = covariance;
        p_final
            .fixed_view_mut::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
            .copy_from(&fused_p_gravity);
        p_final
            .fixed_view_mut::<SC_STATES, GRAV_STATES>(0, SC_STATES)
            .copy_from(&p_sg_dagger_upper);
        p_final
            .fixed_view_mut::<GRAV_STATES, SC_STATES>(SC_STATES, 0)
            .copy_from(&p_sg_dagger_lower);
        let p_final = (p_final + p_final.transpose()) * 0.5;
        (x_final, p_final)
    }
}

impl<F: Filter> Filter for CIFilter<F> {
    fn new(
        initial_state_guess: EstimatorVector,
        initial_state_covariance: EstimatorMatrix,
        process_noise: EstimatorMatrix,
    ) -> Self {
        Self {
            filter: F::new(initial_state_guess, initial_state_covariance, process_noise),
        }
    }

    fn estimate(&self) -> EstimatorVector {
        self.filter.estimate()
    }

    fn covariance(&self) -> crate::config::EstimatorMatrix {
        self.filter.covariance()
    }

    fn set_estimate(&mut self, x: crate::config::EstimatorVector) {
        self.filter.set_estimate(x);
    }

    fn set_covariance(&mut self, p: crate::config::EstimatorMatrix) {
        self.filter.set_covariance(p);
    }

    fn predict(&mut self, dt: f64, ephemeris: &StepEphemeris) {
        self.filter.predict(dt, ephemeris);
    }

    fn update<const M: usize, Meas: crate::measurements::MeasurementModel<M>>(
        &mut self,
        model: &Meas,
        z: &nalgebra::SVector<f64, M>,
    ) -> f64 {
        self.filter.update(model, z)
    }
}
