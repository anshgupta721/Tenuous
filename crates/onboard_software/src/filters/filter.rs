use nalgebra::SVector;

use crate::config::{EstimatorMatrix, EstimatorVector};
use crate::measurements::MeasurementModel;
use crate::propagator::StepEphemeris;

pub trait Filter {
    fn new(
        initial_state_guess: EstimatorVector,
        initial_state_covariance: EstimatorMatrix,
        process_noise: EstimatorMatrix,
    ) -> Self;
    fn predict(&mut self, dt: f64, ephemeris: &StepEphemeris);
    fn update<const M: usize, Meas: MeasurementModel<M>>(
        &mut self,
        model: &Meas,
        z: &SVector<f64, M>,
    ) -> f64;
    fn set_estimate(&mut self, x: EstimatorVector);
    fn set_covariance(&mut self, p: EstimatorMatrix);
    fn estimate(&self) -> EstimatorVector;
    fn covariance(&self) -> EstimatorMatrix;
}
