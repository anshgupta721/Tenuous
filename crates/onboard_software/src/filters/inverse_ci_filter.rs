// use crate::config::{EstimatorVector, GRAV_STATES, GravityMatrix, GravityVector, SC_STATES};
// use crate::filters::filter::Filter;
// use crate::filters::gravity_fusion::GravityFusion;
// use crate::filters::ci_filter::choose_weights;

// pub fn weights_for_log_det_minimization() {

// }

// pub struct InverseCIFilter<F: Filter> {
//     filter: F,
// }

// // impl<F: Filter> InverseCIFilter<F> {
// //     fn ici_pair(packet1: (GravityVector, GravityMatrix), packet2: (GravityVector, GravityMatrix)) {

// //     }
// // }

// impl<F: Filter> GravityFusion for InverseCIFilter<F> {
//     type Packet = (GravityVector, GravityMatrix);

//     fn gravity_estimate(&self) -> GravityVector {
//         self.filter
//             .estimate()
//             .fixed_rows::<GRAV_STATES>(SC_STATES)
//             .into()
//     }
//     fn gravity_covariance(&self) -> GravityMatrix {
//         self.filter
//             .covariance()
//             .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
//             .into()
//     }

//     fn gravity_packet(&self) -> Self::Packet {
//         (self.gravity_estimate(), self.gravity_covariance())
//     }

//     /// Replace the gravity block and correct the rest of the state consistently.
//     fn apply_gravity_fusion(&mut self, gravity_msg: &[Self::Packet]) {
//         // Receives mean, covariance
//         let n_craft = gravity_msg.len();
//         let Some(own_info) = self.gravity_covariance().try_inverse() else {
//             return;
//         };

//         let mut infos: Vec<GravityMatrix> = Vec::with_capacity(gravity_msg.len() + 1);
//         infos.push(own_info);
//         infos.extend(gravity_msg.iter().map(|(_, info)| info.try_inverse().unwrap()));

//         let mut 
//         let weights = ;
//         let e 

//         let own_w_info = weights[0] * own_info;

//         let mut info_sum = own_w_info;
//         let mut info_mean_sum = own_w_info * self.gravity_estimate();

//         for ((mean, info), w) in gravity_msg.iter().zip(&weights[1..]) {
//             let w_info = *w * info;
//             info_sum += w_info;
//             info_mean_sum += w_info * mean;
//         }
//         let final_covariance = info_sum.try_inverse().unwrap();
//         let final_mean = final_covariance * info_mean_sum;

//         let mut x_final = self.filter.estimate();
//         x_final
//             .fixed_rows_mut::<GRAV_STATES>(SC_STATES)
//             .copy_from(&final_mean);

//         let mut p_final = self.filter.covariance();
//         p_final
//             .fixed_view_mut::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
//             .copy_from(&final_covariance);

//         self.filter.set_estimate(x_final);
//         self.filter.set_covariance(p_final);
//     }
// }

// impl<F: Filter> Filter for InverseCIFilter<F> {
//     fn new(
//         initial_state_guess: crate::config::EstimatorVector,
//         initial_state_covariance: crate::config::EstimatorMatrix,
//         process_noise: crate::config::EstimatorMatrix,
//     ) -> Self {
//         Self {
//             filter: F::new(initial_state_guess, initial_state_covariance, process_noise),
//         }
//     }

//     fn estimate(&self) -> EstimatorVector {
//         self.filter.estimate()
//     }

//     fn covariance(&self) -> crate::config::EstimatorMatrix {
//         self.filter.covariance()
//     }

//     fn set_estimate(&mut self, x: crate::config::EstimatorVector) {
//         self.filter.set_estimate(x);
//     }

//     fn set_covariance(&mut self, p: crate::config::EstimatorMatrix) {
//         self.filter.set_covariance(p);
//     }

//     fn predict(
//         &mut self,
//         epoch: anise::prelude::Epoch,
//         dt: f64,
//         almanac: &anise::prelude::Almanac,
//     ) {
//         self.filter.predict(epoch, dt, almanac);
//     }

//     fn update<const M: usize, Meas: crate::measurements::MeasurementModel<M>>(
//         &mut self,
//         model: &Meas,
//         z: &nalgebra::SVector<f64, M>,
//     ) -> f64 {
//         self.filter.update(model, z)
//     }
// }
