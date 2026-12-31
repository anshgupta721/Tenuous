use anise::prelude::*;

use dynamics::gravity::spherical_harmonics::HarmonicCoeffs;

use onboard_software::config::{EstimatorMatrix, EstimatorVector};
use onboard_software::filters::ci_filter::CIFilter;
use onboard_software::filters::ekf::BaseEKF;
use onboard_software::filters::split_ci_filter::SplitCIFilter;
use onboard_software::measurements::{LinearMeasurement, Models};
use onboard_software::propagator::StepEphemeris;
use onboard_software::swarms::centralized_swarm::CentralizedSwarm;
use onboard_software::swarms::ci_swarm::{CovarianceIntersectionSwarm, LoopMode};
use onboard_software::swarms::independent_swarm::IndependentSwarm;
use onboard_software::swarms::swarm_navigation::SwarmNavigation;
use sensor_models::sensors::{
    POS_SIGMA, PosVelSensor, Sensor, SensorID, SensorVector, SpacecraftSuite, SwarmSensors,
    VEL_SIGMA, sensor_rng_generator,
};

use crate::graph::Graph;
use crate::plant::StateVector;

use crate::history::History;
use crate::world::World;

pub struct NavRun<N: SwarmNavigation> {
    pub nav: N,
    pub history: History,
}

impl<N: SwarmNavigation> NavRun<N> {
    pub fn new(nav: N, world: &World, steps: usize, full_cov: bool) -> Self {
        let n_craft = world.crafts.len();
        let mut history = History::with_capacity(steps, n_craft);
        // if full_cov {
        //     history.cov_full.extend(nav.covariance());
        // }
        Self { nav, history }
    }

    pub fn step(
        &mut self,
        world: &mut World,
        meas_models: &Models,
        sensor_measurements: &[SensorVector],
        ephemeris: &StepEphemeris,
        neighbors: &[Vec<bool>],
        full_covariance_flag: bool,
        save: bool,
    ) -> Vec<f64> {
        // Propagate every spacecraft forward
        self.nav.predict(ephemeris.dt, &ephemeris);

        // Add the predict step covariance matrix to full covariance history
        if full_covariance_flag {
            self.history.cov_full.extend(self.nav.covariance());
        }

        // Correct step using linear measurement
        let nis = self.nav.correct(&meas_models.pos_vel, sensor_measurements);

        // Any future information fusion step here should be run based on the communication graph
        if (save) {
            self.nav.fuse(neighbors);
        }

        nis
    }

    pub fn record(&mut self, world: &World, nis: Vec<f64>, full_covariance_flag: bool) {
        self.history
            .record(world, &self.nav, nis, full_covariance_flag);
    }
}

pub fn run(
    world: &mut World,
    sensors: &mut SwarmSensors,
    models: &Models,
    comm_graph: &mut Graph,
    t_end: f64,
    dt: f64,
    save_every: f64,
    full_covariance_flag: bool,
    mut independent: NavRun<IndependentSwarm<BaseEKF>>,
    mut centralized: NavRun<CentralizedSwarm>,
    // mut covariance_intersection: NavRun<CovarianceIntersectionSwarm<CIFilter<BaseEKF>>>,
    mut open_ci: NavRun<CovarianceIntersectionSwarm<CIFilter<BaseEKF>>>,
    mut open_sci: NavRun<CovarianceIntersectionSwarm<SplitCIFilter>>,
) -> Vec<History> {
    let n = ((t_end - world.t) / dt).ceil() as usize + 1;
    let n_craft = world.crafts.len();
    let save_steps = ((save_every / dt).round() as usize).max(1);

    independent.record(world, vec![f64::NAN; n_craft], full_covariance_flag);
    centralized.record(world, vec![f64::NAN; n_craft], full_covariance_flag);
    open_ci.record(world, vec![f64::NAN; n_craft], full_covariance_flag);
    open_sci.record(world, vec![f64::NAN; n_craft], full_covariance_flag);

    // covariance_intersection.record(world, vec![f64::NAN; n_craft], full_covariance_flag);

    for i in 0..n {
        let k = i + 1;
        let save = k % save_steps == 0 || k == n;

        // Update the ephemeris at each timestep
        let ephemeris = &world.update_ephemeris(dt);

        // Propagate all spacecraft from n to n+1
        world.step(ephemeris);

        // Update pose of the shape
        world.update_shape_pose();

        // Set communication graph
        world.line_of_sight(n_craft, comm_graph);

        // Generate measurements for each spacecraft
        let craft_states: Vec<StateVector> = world.crafts.iter().map(|craft| craft.x).collect();
        let meas = sensors.measurements(&craft_states);
        let neighbors = comm_graph.get_graph();

        if save {
            independent.history.record_graph(&neighbors);
            centralized.history.record_graph(&neighbors);
            open_ci.history.record_graph(&neighbors);
            open_sci.history.record_graph(&neighbors);
        }
        // covariance_intersection.history.record_graph(&neighbors);

        // Give the centralized swarm the current graph before it steps
        centralized.nav.set_neighbors(&neighbors);

        // Step all navigation algorithms
        let ind_nis = independent.step(
            world,
            &models,
            &meas,
            ephemeris,
            &neighbors,
            full_covariance_flag,
            save,
        );
        let cent_nis = centralized.step(
            world,
            &models,
            &meas,
            ephemeris,
            &neighbors,
            full_covariance_flag,
            save,
        );
        // let ci_nis = covariance_intersection.step(
        //     world,
        //     &models,
        //     &meas,
        //     ephemeris,
        //     &neighbors,
        //     full_covariance_flag,
        // );
        let open_ci_nis = open_ci.step(
            world,
            &models,
            &meas,
            ephemeris,
            &neighbors,
            full_covariance_flag,
            save,
        );
        let open_sci_nis = open_sci.step(
            world,
            &models,
            &meas,
            ephemeris,
            neighbors,
            full_covariance_flag,
            save,
        );

        // Extract data and send it out
        if save {
            independent.record(world, ind_nis, full_covariance_flag);
            centralized.record(world, cent_nis, full_covariance_flag);
            open_ci.record(world, open_ci_nis, full_covariance_flag);
            open_sci.record(world, open_sci_nis, full_covariance_flag);
        }
        // covariance_intersection.record(world, ci_nis, full_covariance_flag);
    }
    println!("Exited the simulation loop");
    vec![
        independent.history,
        centralized.history,
        // covariance_intersection.history,
        open_ci.history,
        open_sci.history,
    ]
}

pub fn sim_stepper(
    epoch_0: Epoch,
    x_0: Vec<StateVector>,
    est_x_0: Vec<EstimatorVector>,
    p_0: Vec<EstimatorMatrix>,
    q: Vec<EstimatorMatrix>,
    t_span: [f64; 2],
    dt: f64,
    mu: f64,
    harmonics: HarmonicCoeffs,
    save_every: f64,
    full_covariance_flag: bool,
    seed: u64,
) -> Vec<History> {
    let n_craft = x_0.len();
    let mut world = World::new(epoch_0, &x_0, t_span[0], seed, mu, harmonics);
    let suites: Vec<SpacecraftSuite> = (0..n_craft)
        .map(|c| {
            SpacecraftSuite::new(
                vec![Box::new(PosVelSensor::new(SensorID::new(0))) as Box<dyn Sensor>],
                sensor_rng_generator(seed, c, 0),
            )
        })
        .collect();

    let mut swarm = SwarmSensors::new(suites);

    // Measurement models defined here
    let models = Models {
        pos_vel: LinearMeasurement::position_velocity(POS_SIGMA, VEL_SIGMA),
    };

    let mut comm_graph = Graph::new(n_craft);

    let n = ((t_span[1] - world.t) / dt).ceil() as usize + 1;

    let independent = NavRun::new(
        IndependentSwarm::<BaseEKF>::new(est_x_0.clone(), p_0.clone(), q.clone()),
        &world,
        n,
        full_covariance_flag,
    );

    let centralized = NavRun::new(
        CentralizedSwarm::new(est_x_0.clone(), p_0.clone(), q.clone()),
        &world,
        n,
        full_covariance_flag,
    );
    // let ci = NavRun::new(
    //     CovarianceIntersectionSwarm::<CIFilter<BaseEKF>>::new(est_x_0.clone(), p_0.clone(), q.clone()),
    //     &world,
    //     n,
    //     full_covariance_flag,
    // );

    let open_ci = NavRun::new(
        CovarianceIntersectionSwarm::<CIFilter<BaseEKF>>::new(
            est_x_0.clone(),
            p_0.clone(),
            q.clone(),
        )
        .with_mode(LoopMode::Open),
        &world,
        n,
        full_covariance_flag,
    );

    let open_sci = NavRun::new(
        CovarianceIntersectionSwarm::<SplitCIFilter>::new(est_x_0.clone(), p_0.clone(), q.clone())
            .with_mode(LoopMode::Open),
        &world,
        n,
        full_covariance_flag,
    );

    run(
        &mut world,
        &mut swarm,
        &models,
        &mut comm_graph,
        t_span[1],
        dt,
        save_every,
        full_covariance_flag,
        independent,
        centralized,
        open_ci,
        open_sci,
    )
}
