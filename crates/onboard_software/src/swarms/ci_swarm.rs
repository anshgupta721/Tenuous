use nalgebra::SVector;

use crate::config::{EstimatorMatrix, EstimatorVector, GravityMatrix, GravityVector};
use crate::filters::filter::Filter;
use crate::filters::gravity_fusion::GravityFusion;
use crate::propagator::StepEphemeris;
use crate::swarms::swarm_navigation::SwarmNavigation;

pub enum LoopMode {
    Open,
    Closed,
}

pub struct CovarianceIntersectionSwarm<F: Filter> {
    filters: Vec<F>,
    mode: LoopMode,
    fused: Vec<Option<(EstimatorVector, EstimatorMatrix)>>,
}

impl<F: Filter> CovarianceIntersectionSwarm<F> {
    pub fn with_mode(mut self, mode: LoopMode) -> Self {
        self.mode = mode;
        self
    }

    fn clear_fused(&mut self) {
        self.fused.iter_mut().for_each(|f| *f = None);
    }
}

impl<F> SwarmNavigation for CovarianceIntersectionSwarm<F>
where
    F: Filter + GravityFusion<Packet = (GravityVector, GravityMatrix)>,
{
    fn new(
        initial_estimates: Vec<crate::config::EstimatorVector>,
        initial_covariances: Vec<crate::config::EstimatorMatrix>,
        q_matrices: Vec<crate::config::EstimatorMatrix>,
    ) -> Self {
        let mut filters: Vec<F> = Vec::with_capacity(initial_estimates.len());
        for i in 0..initial_estimates.len() {
            filters.push(F::new(
                initial_estimates[i],
                initial_covariances[i],
                q_matrices[i],
            ));
        }
        let fused = vec![None; filters.len()];
        Self {
            filters,
            mode: LoopMode::Closed,
            fused,
        }
    }

    fn estimates(&self) -> Vec<crate::config::EstimatorVector> {
        self.filters
            .iter()
            .zip(&self.fused)
            .map(|(filter, fused)| match fused {
                Some((x, _)) => *x,
                None => filter.estimate(),
            })
            .collect()
    }

    fn covariance(&self) -> Vec<crate::config::EstimatorMatrix> {
        self.filters
            .iter()
            .zip(&self.fused)
            .map(|(filter, fused)| match fused {
                Some((_, p)) => *p,
                None => filter.covariance(),
            })
            .collect()
    }

    fn predict(&mut self, dt: f64, ephemeris: &StepEphemeris) {
        self.clear_fused();
        for filter in self.filters.iter_mut() {
            filter.predict(dt, ephemeris);
        }
    }

    fn correct<const M: usize, Meas: crate::measurements::MeasurementModel<M>>(
        &mut self,
        model: &Meas,
        y: &[SVector<f64, M>],
    ) -> Vec<f64> {
        let measurements: Vec<&SVector<f64, M>> = y.iter().collect();
        let mut nis_vector: Vec<f64> = Vec::new();
        self.clear_fused();
        for (i, filter) in self.filters.iter_mut().enumerate() {
            nis_vector.push(filter.update::<M, Meas>(model, measurements[i]));
        }
        nis_vector
    }

    fn fuse(&mut self, neighbors: &[Vec<bool>]) {
        let crafts = self.filters.len();

        let snapshot: Vec<(GravityVector, GravityMatrix)> = self
            .filters
            .iter()
            .map(|filter| {
                (
                    filter.gravity_estimate(),
                    filter.gravity_covariance().try_inverse().unwrap(),
                )
            })
            .collect();

        for i in 0..crafts {
            // If the craft is visible, then fuse the information
            let packets: Vec<(GravityVector, GravityMatrix)> = (0..crafts)
                .filter(|&j| j != i && neighbors[i][j])
                .map(|j| snapshot[j])
                .collect();
            let (x, p) = self.filters[i].fuse_gravity(&packets);

            match self.mode {
                LoopMode::Closed => {
                    self.filters[i].set_estimate(x);
                    self.filters[i].set_covariance(p);
                }
                LoopMode::Open => self.fused[i] = Some((x, p)),
            }
        }
    }
}
