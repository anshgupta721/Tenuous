use std::collections::VecDeque;
use anise::prelude::*;
use nalgebra::{DMatrix, DVector, SMatrix, SVector};

use crate::config::{EstimatorMatrix, EstimatorVector, GRAV_STATES, SC_STATES};
use crate::filters::centralized_ekf::{CentralizedEKF, craft_index};
use crate::measurements::MeasurementModel;
use crate::swarms::swarm_navigation::SwarmNavigation;

pub struct CentralizedSwarm {
    filter: CentralizedEKF,
    hub: usize,
    available: Vec<bool>,
}

impl CentralizedSwarm {
    pub fn set_neighbors(&mut self, neighbors: &[Vec<bool>]) {
        let n = neighbors.len();
        let mut reachable = vec![false; n];
        let mut queue = VecDeque::new();

        // The hub always has its own measurement
        reachable[self.hub] = true;
        queue.push_back(self.hub);

        // BFS over the comm graph: anyone with a (multi-hop) path to the hub can relay data
        while let Some(u) = queue.pop_front() {
            for v in 0..n {
                if neighbors[u][v] && !reachable[v] {
                    reachable[v] = true;
                    queue.push_back(v);
                }
            }
        }
        self.available = reachable;
    }
}

impl SwarmNavigation for CentralizedSwarm {
    fn new(
        initial_estimates: Vec<EstimatorVector>,
        initial_covariances: Vec<EstimatorMatrix>,
        q_matrices: Vec<EstimatorMatrix>,
    ) -> Self {
        let crafts = initial_estimates.len();
        let n = SC_STATES * crafts + GRAV_STATES;

        // Build dynamic vectors and matrices to pass into the centralized filter
        let mut x0 = DVector::<f64>::zeros(n);
        let mut p0 = DMatrix::<f64>::zeros(n, n);

        // Populate the new containers with the gravitational field first then each spacecraft's state
        x0.rows_mut(0, GRAV_STATES)
            .copy_from(&initial_estimates[0].fixed_rows::<GRAV_STATES>(SC_STATES));

        p0.view_mut((0, 0), (GRAV_STATES, GRAV_STATES)).copy_from(
            &initial_covariances[0].fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES),
        );

        for craft in 0..crafts {
            let f = GRAV_STATES + craft * SC_STATES;
            x0.rows_mut(f, SC_STATES)
                .copy_from(&initial_estimates[craft].fixed_rows::<SC_STATES>(0));
            p0.view_mut((f, f), (SC_STATES, SC_STATES))
                .copy_from(&initial_covariances[craft].fixed_view::<SC_STATES, SC_STATES>(0, 0));
        }

        let q_sc: Vec<SMatrix<f64, SC_STATES, SC_STATES>> = q_matrices
            .iter()
            .map(|q| q.fixed_view::<SC_STATES, SC_STATES>(0, 0).into_owned())
            .collect();

        let filter: CentralizedEKF = CentralizedEKF::new(x0, p0, q_sc);
        Self {
            filter,
            hub: 0,
            available: vec![true; crafts],
        }
    }

    fn predict(&mut self, epoch: Epoch, dt: f64, almanac: &Almanac) {
        self.filter.predict(epoch, dt, almanac);
    }

    fn correct<const M: usize, Meas: MeasurementModel<M>>(
        &mut self,
        model: &Meas,
        y: &[SVector<f64, M>],
    ) -> Vec<f64> {
        let mut nis = Vec::with_capacity(y.len());
        let states = self.filter.state_dim();
        for i in 0..y.len() {
            if !self.available[i]{
                nis.push(f64::NAN);
                continue;
            }

            // Local estimator state for craft i (spacecraft states + gravity states)
            let local_state = self.filter.local_state(i);
            let mz_local = model.predict(&local_state);
            let h_local = model.jacobian(&local_state);
            let r = model.noise(&local_state);
            let innov = y[i] - mz_local;
            let sc_state_index = craft_index(i);
            let mut h = DMatrix::<f64>::zeros(M, states);

            h.view_mut((0, sc_state_index), (M, SC_STATES))
                .copy_from(&h_local.fixed_columns::<SC_STATES>(0));
            h.view_mut((0, 0), (M, GRAV_STATES))
                .copy_from(&h_local.fixed_columns::<GRAV_STATES>(SC_STATES));

            nis.push(self.filter.local_correct(
                &h,
                &DVector::from_column_slice(innov.as_slice()),
                &DMatrix::from_column_slice(M, M, r.as_slice()),
            ));
        }
        nis
    }

    fn fuse(&mut self, _neighbors: &[Vec<bool>]) {
        
    }

    fn estimates(&self) -> Vec<EstimatorVector> {
        self.filter.get_estimate()
    }

    fn covariance(&self) -> Vec<EstimatorMatrix> {
        self.filter.get_covariance()
    }
}
