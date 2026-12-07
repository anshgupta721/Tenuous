
use estimation::analysis::statistics::squared_mahalanobis_distance;

use onboard_software::config::{EstimatorMatrix, EstimatorVector, GRAV_STATES, SC_STATES};
use onboard_software::swarms::swarm_navigation::SwarmNavigation;

use crate::plant::StateVector;
use crate::world::World;

pub struct History {
    // pub n_craft: usize,
    pub t: Vec<f64>,
    pub truth: Vec<StateVector>, // [step][craft][NX]       Spacecraft1-tk(x, y, z, vx, vy, vz)----
    pub est: Vec<EstimatorVector>, // [step][craft][EST_STATES]
    pub var: Vec<EstimatorVector>, // [step][craft][update][row][col]
    pub nees_sc: Vec<f64>,       // [step][craft]
    pub nees_grav_par: Vec<f64>, // [step][craft]
    pub nees_full_matrix: Vec<f64>, // [step][craft]
    pub nis_pos_vel: Vec<f64>,   // [step][craft]
    pub snap_idx: Vec<usize>,    // step indices where full covariances are saved
    pub cov_snap: Vec<EstimatorMatrix>, // snap_idx.len() * n_craft, post-update
    pub cov_full: Vec<EstimatorMatrix>, // predict/update, only if full_cov is true
    pub graph: Vec<u8>,
}

impl History {
    pub fn with_capacity(steps: usize, n_craft: usize) -> Self {
        Self {
            // n_craft,
            t: Vec::with_capacity(steps),
            truth: Vec::with_capacity(steps * n_craft),
            est: Vec::with_capacity(steps * n_craft),
            var: Vec::with_capacity(steps * n_craft),
            nees_sc: Vec::with_capacity(steps * n_craft),
            nees_grav_par: Vec::with_capacity(steps * n_craft),
            nees_full_matrix: Vec::with_capacity(steps * n_craft),
            nis_pos_vel: Vec::with_capacity(steps * n_craft),
            snap_idx: Vec::new(),
            cov_snap: Vec::new(),
            cov_full: Vec::new(),
            graph: Vec::new(),
        }
    }

    pub fn record_graph(&mut self, neighbors: &[Vec<bool>]) {
        for row in neighbors {
            self.graph.extend(row.iter().map(|&b| b as u8));
        }
    }

    pub fn record<SwrmNav: SwarmNavigation>(
        &mut self,
        world: &World,
        swarm_navigation: &SwrmNav,
        mut nis: Vec<f64>,
        full_covariance_flag: bool,
    ) {
        let n_craft = world.crafts.len();
        let swarm_estimates = swarm_navigation.estimates();
        let swarm_covariances = swarm_navigation.covariance();
        let gravity_parameters = world.harmonics.to_parameters();
        let mut true_gravity = Vec::with_capacity(GRAV_STATES);
        true_gravity.push(world.mu);
        true_gravity.extend_from_slice(&gravity_parameters[..GRAV_STATES - 1]);
        self.nis_pos_vel.append(&mut nis);
        for craft in 0..n_craft {
            let x_hat = &swarm_estimates[craft];
            let p = &swarm_covariances[craft];
            let mut full_truth_vector = EstimatorVector::zeros();
            full_truth_vector
                .fixed_rows_mut::<SC_STATES>(0)
                .copy_from(&world.crafts[craft].x);
            full_truth_vector
                .fixed_rows_mut::<GRAV_STATES>(6)
                .copy_from_slice(&true_gravity[..GRAV_STATES]);
            let full_error = full_truth_vector - x_hat;

            self.nees_full_matrix
                .push(squared_mahalanobis_distance(full_error, *p).unwrap_or(f64::NAN));

            let sc_error = full_error.fixed_rows::<SC_STATES>(0).into_owned();
            let p_sc = p.fixed_view::<SC_STATES, SC_STATES>(0, 0).into_owned();
            self.nees_sc
                .push(squared_mahalanobis_distance(sc_error, p_sc).unwrap_or(f64::NAN));

            let grav_error = full_error.fixed_rows::<GRAV_STATES>(SC_STATES).into_owned();
            let p_grav = p
                .fixed_view::<GRAV_STATES, GRAV_STATES>(SC_STATES, SC_STATES)
                .into_owned();
            self.nees_grav_par
                .push(squared_mahalanobis_distance(grav_error, p_grav).unwrap_or(f64::NAN));
            // Add the correct step covariance matrix to full covariance history
            self.var.push(p.diagonal());
        }

        if full_covariance_flag {
            self.cov_full
                .extend((0..n_craft).map(|i| swarm_navigation.covariance()[i]));
        }
        
        // Save data from each spacecraft
        // Save truth and estimates
        self.t.push(world.t);
        self.truth.extend(world.crafts.iter().map(|c| c.x));
        self.est.extend(swarm_estimates.iter().copied());
    }
}