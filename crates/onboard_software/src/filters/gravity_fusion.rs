use crate::{config::{EstimatorMatrix, EstimatorVector, GravityMatrix, GravityVector}};
use crate::filters::filter::Filter;

pub trait GravityFusion: Filter {
    type Packet: Clone;

    fn gravity_estimate(&self) -> GravityVector;
    fn gravity_covariance(&self) -> GravityMatrix;
    fn gravity_packet(&self) -> Self::Packet;
    /// Replace the gravity block and correct the rest of the state consistently.
    fn fuse_gravity(&self, gravity_msg: &[Self::Packet]) -> (EstimatorVector, EstimatorMatrix);

    fn apply_gravity_fusion(&mut self, gravity_msg: &[Self::Packet]) {
        let (x, p) = self.fuse_gravity(gravity_msg);
        self.set_estimate(x);
        self.set_covariance(p);

    }
}
