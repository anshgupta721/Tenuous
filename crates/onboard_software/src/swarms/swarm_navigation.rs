use anise::prelude::*;
use nalgebra::SVector;

use crate::config::{EstimatorMatrix, EstimatorVector};
use crate::measurements::MeasurementModel;
use crate::propagator::StepEphemeris;

pub trait SwarmNavigation {
    fn new(
        initial_estimates: Vec<EstimatorVector>,
        initial_covariances: Vec<EstimatorMatrix>,
        q_matrices: Vec<EstimatorMatrix>,
    ) -> Self;
    fn predict(&mut self, dt: f64, ephemeris: &StepEphemeris);
    fn correct<const M: usize, Meas: MeasurementModel<M>>(
        &mut self,
        model: &Meas,
        y: &[SVector<f64, M>],
    ) -> Vec<f64>;
    fn fuse(&mut self, neighbors: &[Vec<bool>]);
    fn estimates(&self) -> Vec<EstimatorVector>;
    fn covariance(&self) -> Vec<EstimatorMatrix>;
}
