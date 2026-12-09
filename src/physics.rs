//! In-plane motion of a charged particle in a Penning trap.
//!
//! The particle (mass `m`, charge `q > 0`) moves in the xy-plane in a uniform
//! magnetic field `B` along z and a potential `V = k (x^2 + y^2) / 2`. With
//! `k < 0` this is the radial motion of a Penning trap.
//!
//! # Notation
//!
//! - `omega_c = q B / m`: cyclotron frequency.
//! - `omega_0^2 = k / m`: trap strength, negative when `k < 0`.
//! - `omega' = sqrt(omega_0^2 + omega_c^2 / 4)`: oscillator frequency seen in
//!   the frame rotating at `-omega_c / 2`, where the magnetic force drops out.
//! - `lambda = -omega_c / 2 +/- omega'`: signed angular frequency of a normal
//!   mode. Positive is counterclockwise.
//! - `gamma`: drag rate, for a drag force `-gamma m v`.
//!
//! # Equations of motion
//!
//! Dividing `m a = q v x B - k r - gamma m v` by `m`:
//!
//! ```text
//! a_x =  omega_c v_y - omega_0^2 x - gamma v_x
//! a_y = -omega_c v_x - omega_0^2 y - gamma v_y
//! ```
//!
//! # Units
//!
//! Units are arbitrary but consistent: every frequency is in the same unit and
//! times are in its inverse. A convenient choice is `omega_c = 1`.

// Nothing in the UI uses this module yet.
// #![allow(dead_code)]

/// Trap parameters, expressed as frequencies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// Cyclotron frequency, `omega_c = q B / m`.
    pub omega_c: f64,
    /// Trap strength, `omega_0^2 = k / m`. Negative for a Penning trap (`k < 0`).
    pub omega0_sq: f64,
    /// Drag rate `gamma`, for a drag force `-gamma m v`. Zero for no drag.
    pub gamma: f64,
}

/// Position and velocity of the particle in the lab frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
}

/// Signed angular frequencies of the two circular normal modes.
///
/// Positive is counterclockwise, negative is clockwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeFrequencies {
    /// Fast mode, `lambda_c = -(omega' + omega_c / 2)`.
    pub cyclotron: f64,
    /// Slow drift mode, `lambda_m = omega' - omega_c / 2`.
    pub magnetron: f64,
}

impl Params {
    /// `omega'^2 = omega_0^2 + omega_c^2 / 4`.
    ///
    /// In the frame rotating at `-omega_c / 2` the particle is a 2D isotropic
    /// oscillator of frequency `omega'`. This is its square, which is zero or
    /// negative when the trap cannot confine the particle.
    pub fn omega_prime_sq(&self) -> f64 {
        self.omega0_sq + 0.25 * self.omega_c * self.omega_c
    }

    /// Whether the motion is bounded, i.e. `omega'^2 > 0`.
    pub fn is_bound(&self) -> bool {
        self.omega_prime_sq() > 0.0
    }

    /// `omega'`, or `None` if the motion is unbounded.
    pub fn omega_prime(&self) -> Option<f64> {
        self.is_bound().then(|| self.omega_prime_sq().sqrt())
    }

    /// Normal-mode frequencies `lambda = -omega_c / 2 +/- omega'`, or `None`
    /// if the motion is unbounded. These are the frequencies without drag.
    pub fn mode_frequencies(&self) -> Option<ModeFrequencies> {
        let omega_prime = self.omega_prime()?;
        let half_omega_c = 0.5 * self.omega_c;
        Some(ModeFrequencies {
            cyclotron: -(omega_prime + half_omega_c),
            magnetron: omega_prime - half_omega_c,
        })
    }

    /// Acceleration `(a_x, a_y)` of a particle in the given state, from the
    /// magnetic, trap and drag forces.
    pub fn acceleration(&self, state: &State) -> (f64, f64) {
        let State { x, y, vx, vy } = *state;
        (
            self.omega_c * vy - self.omega0_sq * x - self.gamma * vx,
            -self.omega_c * vx - self.omega0_sq * y - self.gamma * vy,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn mode_frequencies_solve_the_characteristic_equation() {
        // lambda^2 + omega_c lambda - omega_0^2 = 0
        for omega0_sq in [-0.2, -0.05, 0.0, 0.3, 4.0] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let modes = params.mode_frequencies().unwrap();
            for lambda in [modes.cyclotron, modes.magnetron] {
                let residual = lambda * lambda + params.omega_c * lambda - omega0_sq;
                assert_close(residual, 0.0, 1e-12);
            }
        }
    }

    #[test]
    fn free_particle_has_pure_cyclotron_motion() {
        let params = Params {
            omega_c: 2.0,
            omega0_sq: 0.0,
            gamma: 0.0,
        };
        let modes = params.mode_frequencies().unwrap();
        assert_close(modes.cyclotron, -2.0, 1e-12);
        assert_close(modes.magnetron, 0.0, 1e-12);
    }

    #[test]
    fn magnetron_direction_follows_the_sign_of_k() {
        let bowl = Params {
            omega_c: 1.0,
            omega0_sq: 0.1,
            gamma: 0.0,
        };
        let hill = Params {
            omega_c: 1.0,
            omega0_sq: -0.1,
            gamma: 0.0,
        };
        assert!(bowl.mode_frequencies().unwrap().magnetron > 0.0);
        assert!(hill.mode_frequencies().unwrap().magnetron < 0.0);
        assert!(bowl.mode_frequencies().unwrap().cyclotron < 0.0);
        assert!(hill.mode_frequencies().unwrap().cyclotron < 0.0);
    }

    #[test]
    fn strong_field_limit_gives_cyclotron_and_drift_frequencies() {
        // For omega_c >> |omega_0|: lambda_c ~ -omega_c and
        // lambda_m ~ omega_0^2 / omega_c.
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -1e-4,
            gamma: 0.0,
        };
        let modes = params.mode_frequencies().unwrap();
        assert_close(modes.cyclotron, -1.0, 2e-4);
        assert_close(modes.magnetron, -1e-4, 1e-7);
    }

    #[test]
    fn trap_is_unbound_at_and_below_the_stability_threshold() {
        // Bounded only if omega_0^2 > -omega_c^2 / 4.
        let at = |omega0_sq| Params {
            omega_c: 1.0,
            omega0_sq,
            gamma: 0.0,
        };
        assert!(at(-0.24).is_bound());
        assert!(!at(-0.25).is_bound());
        assert!(!at(-0.26).is_bound());
        assert_eq!(at(-0.26).omega_prime(), None);
        assert_eq!(at(-0.26).mode_frequencies(), None);
    }

    #[test]
    fn magnetic_force_turns_a_positive_charge_clockwise() {
        // v along +x gives a along -y.
        let params = Params {
            omega_c: 2.0,
            omega0_sq: 0.0,
            gamma: 0.0,
        };
        let state = State {
            x: 0.3,
            y: -0.7,
            vx: 1.5,
            vy: 0.0,
        };
        assert_eq!(params.acceleration(&state), (0.0, -3.0));
    }

    #[test]
    fn magnetic_force_does_no_work() {
        let params = Params {
            omega_c: 1.7,
            omega0_sq: 0.0,
            gamma: 0.0,
        };
        let state = State {
            x: 0.0,
            y: 0.0,
            vx: 0.6,
            vy: -1.1,
        };
        let (ax, ay) = params.acceleration(&state);
        assert_close(ax * state.vx + ay * state.vy, 0.0, 1e-12);
    }

    #[test]
    fn trap_force_points_inward_for_a_bowl_and_outward_for_a_hill() {
        let at_rest = State {
            x: 2.0,
            y: -1.0,
            vx: 0.0,
            vy: 0.0,
        };
        let with_trap = |omega0_sq| Params {
            omega_c: 1.0,
            omega0_sq,
            gamma: 0.0,
        };
        assert_eq!(with_trap(0.5).acceleration(&at_rest), (-1.0, 0.5));
        assert_eq!(with_trap(-0.5).acceleration(&at_rest), (1.0, -0.5));
    }

    #[test]
    fn drag_opposes_the_velocity() {
        let params = Params {
            omega_c: 0.0,
            omega0_sq: 0.0,
            gamma: 0.5,
        };
        let state = State {
            x: 1.0,
            y: 1.0,
            vx: 2.0,
            vy: -4.0,
        };
        assert_eq!(params.acceleration(&state), (-1.0, 2.0));
    }

    #[test]
    fn a_mode_circle_has_exactly_the_centripetal_acceleration() {
        // A particle at (r, 0) moving at (0, r lambda) is on a circle of radius
        // r at angular rate lambda, which needs a = (-lambda^2 r, 0).
        let radius = 1.3;
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let modes = params.mode_frequencies().unwrap();
            for lambda in [modes.cyclotron, modes.magnetron] {
                let state = State {
                    x: radius,
                    y: 0.0,
                    vx: 0.0,
                    vy: radius * lambda,
                };
                let (ax, ay) = params.acceleration(&state);
                assert_close(ax, -lambda * lambda * radius, 1e-12);
                assert_close(ay, 0.0, 1e-12);
            }
        }
    }
}
