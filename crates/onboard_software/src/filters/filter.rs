use anise::prelude::*;
use nalgebra::SVector;

use dynamics::gravity::spherical_harmonics::HarmonicCoeffs;

use crate::config::{EstimatorMatrix, EstimatorVector, GravityMatrix};
use crate::measurements::MeasurementModel;

pub trait Filter {
    fn new(
        initial_state_guess: EstimatorVector,
        initial_state_covariance: EstimatorMatrix,
        process_noise: EstimatorMatrix,
    ) -> Self;
    fn predict(&mut self, epoch: Epoch, dt: f64, almanac: &Almanac);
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
