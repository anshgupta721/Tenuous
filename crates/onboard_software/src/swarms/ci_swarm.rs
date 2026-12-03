use nalgebra::SVector;

use crate::config::{EstimatorMatrix, EstimatorVector, GravityMatrix, GravityVector};
use crate::filters::filter::Filter;
use crate::filters::gravity_fusion::GravityFusion;
use crate::swarms::swarm_navigation::SwarmNavigation;

pub struct CovarianceIntersectionSwarm<F: Filter> {
    filters: Vec<F>,
}

impl<F: Filter> SwarmNavigation for CovarianceIntersectionSwarm<F> {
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
        Self { filters }
    }

    fn estimates(&self) -> Vec<crate::config::EstimatorVector> {
        let mut ests: Vec<EstimatorVector> = Vec::new();
        for i in self.filters.iter() {
            ests.push(i.estimate());
        }
        ests
    }

    fn covariance(&self) -> Vec<crate::config::EstimatorMatrix> {
        let mut covs: Vec<EstimatorMatrix> = Vec::new();
        for i in self.filters.iter() {
            covs.push(i.covariance());
        }
        covs
    }

    fn predict(
        &mut self,
        epoch: anise::prelude::Epoch,
        dt: f64,
        almanac: &anise::prelude::Almanac,
    ) {
        for filter in self.filters.iter_mut() {
            filter.predict(epoch, dt, almanac);
        }
    }

    fn correct<const M: usize, Meas: crate::measurements::MeasurementModel<M>>(
        &mut self,
        model: &Meas,
        y: &Vec<SVector<f64, M>>,
    ) -> Vec<f64> {
        let measurements: Vec<&SVector<f64, M>> = y.iter().collect();
        let mut nis_vector: Vec<f64> = Vec::new();
        for (i, filter) in self.filters.iter_mut().enumerate() {
            nis_vector.push(filter.update::<M, Meas>(model, measurements[i]));
        }
        nis_vector
    }
}

impl<F: Filter + GravityFusion> CovarianceIntersectionSwarm<F> {
    pub fn fuse(&mut self, neighbors: &[Vec<bool>])
    where
        F: GravityFusion<Packet = (GravityVector, GravityMatrix)>,
    {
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

            self.filters[i].apply_gravity_fusion(&packets);
        }
    }
}
