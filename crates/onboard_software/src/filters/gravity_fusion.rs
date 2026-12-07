use crate::config::{GravityMatrix, GravityVector};

pub trait GravityFusion {
    type Packet: Clone;

    fn gravity_estimate(&self) -> GravityVector;
    fn gravity_covariance(&self) -> GravityMatrix;
    fn gravity_packet(&self) -> Self::Packet;
    /// Replace the gravity block and correct the rest of the state consistently.
    fn apply_gravity_fusion(&mut self, gravity_msg: &[Self::Packet]);
}
