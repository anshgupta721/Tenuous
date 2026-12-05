use anise::prelude::*;

use dynamics::gravity::spherical_harmonics::HarmonicCoeffs;

use onboard_software::config::{EstimatorMatrix, EstimatorVector, GRAV_STATES, SC_STATES};
use onboard_software::filters::ekf::BaseEKF;
use onboard_software::measurements::{LinearMeasurement, Models};
use onboard_software::swarms::independent_swarm::IndependentSwarm;
use onboard_software::swarms::swarm_navigation::SwarmNavigation;

use crate::graph::Graph;
use crate::plant::StateVector;
use crate::sensors::{
    POS_SIGMA, PosVelSensor, Sensor, SensorID, SpacecraftSuite, SwarmSensors, VEL_SIGMA,
    sensor_rng_generator, SensorVector,
};
use crate::world::World;
use crate::history::History;

pub fn nav_step<SwrmNav: SwarmNavigation>(swarm_navigation: &mut SwrmNav, meas_models: &Models, sensor_measurements:  &[SensorVector], world: &mut World, dt: f64, neighbors: &[Vec<bool>], history: &mut History, full_covariance_flag: bool) -> Vec<f64> {
    let n_craft = world.crafts.len();
    // Propagate every spacecraft forward
        swarm_navigation.predict(world.epoch(), dt, &world.almanac);

        // Add the predict step covariance matrix to full covariance history
        if full_covariance_flag {
            history
                .cov_full
                .extend((0..n_craft).map(|i| swarm_navigation.covariance()[i]));
        }

        // Correct step using linear measurement
        let nis = swarm_navigation.correct(&meas_models.pos_vel, sensor_measurements);

        // Any future information fusion step here should be run based on the communication graph
        swarm_navigation.fuse(neighbors);

        nis
}

pub fn run<SwrmNav: SwarmNavigation>(
    world: &mut World,
    sensors: &mut SwarmSensors,
    swarm_navigation: &mut SwrmNav,
    models: &Models,
    comm_graph: &mut Graph,
    t_end: f64,
    dt: f64,
    save_every: f64,
    full_covariance_flag: bool,
) -> History {
    let n = ((t_end - world.t) / dt).ceil() as usize + 1;
    let mut history = History::with_capacity(n, world.crafts.len());
    let n_craft = world.crafts.len();
    if full_covariance_flag {
        let p0 = swarm_navigation.covariance();
        history.cov_full.extend(p0.iter().copied()); // stands in for the step-0 "predict" entry
    }

    history.record(
        world,
        swarm_navigation,
        vec![f64::NAN; n_craft],
        full_covariance_flag,
    );

    for _ in 0..n {
        // Propagate all spacecraft from n to n+1
        let epoch = world.step(dt);

        // Update pose of the shape
        world.update_shape_pose();

        // Set communication graph
        world.line_of_sight(n_craft, comm_graph);

        // Generate measurements for each spacecraft
        let meas = sensors.measurements(&world.crafts);

        let nis = nav_step(swarm_navigation, models, &meas, world, dt, comm_graph.get_graph(), &mut history, full_covariance_flag);

        // Extract data and send it out
        history.record(world, swarm_navigation, nis, full_covariance_flag);
    }
    history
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
) -> History {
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

    let mut navigation = IndependentSwarm::<BaseEKF>::new(est_x_0, p_0, q);

    let mut comm_graph = Graph::new(n_craft);

    run(
        &mut world,
        &mut swarm,
        &mut navigation,
        &models,
        &mut comm_graph,
        t_span[1],
        dt,
        save_every,
        full_covariance_flag,
    )
}
