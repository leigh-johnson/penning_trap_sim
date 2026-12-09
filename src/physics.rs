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
//! # Integration
//!
//! [`Params::step`] advances a [`State`] by one fixed timestep with the
//! classical fourth-order Runge-Kutta method (RK4). The error per unit time
//! scales as `dt^4`, so `dt` should be a small fraction of the cyclotron period
//! `2 pi / omega_c`.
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

    /// Time derivative `[v_x, v_y, a_x, a_y]` of the state `[x, y, v_x, v_y]`.
    fn derivative(&self, state: &State) -> [f64; 4] {
        let (ax, ay) = self.acceleration(state);
        [state.vx, state.vy, ax, ay]
    }

    /// Advances `state` by one timestep `dt` using RK4.
    pub fn step(&self, state: &State, dt: f64) -> State {
        let k1 = self.derivative(state);
        let k2 = self.derivative(&state.advanced(&k1, 0.5 * dt));
        let k3 = self.derivative(&state.advanced(&k2, 0.5 * dt));
        let k4 = self.derivative(&state.advanced(&k3, dt));

        let mut slope = [0.0; 4];
        for i in 0..4 {
            slope[i] = (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
        }
        state.advanced(&slope, dt)
    }
}

impl State {
    /// The state moved a time `dt` along the constant derivative
    /// `[v_x, v_y, a_x, a_y]`.
    fn advanced(&self, derivative: &[f64; 4], dt: f64) -> State {
        State {
            x: self.x + dt * derivative[0],
            y: self.y + dt * derivative[1],
            vx: self.vx + dt * derivative[2],
            vy: self.vy + dt * derivative[3],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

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

    /// A particle at `(radius, 0)` on a circle at angular rate `lambda`.
    fn on_circle(radius: f64, lambda: f64) -> State {
        State {
            x: radius,
            y: 0.0,
            vx: 0.0,
            vy: radius * lambda,
        }
    }

    /// Integrates for a total time `duration` in `steps` equal timesteps.
    fn evolve(params: &Params, state: State, duration: f64, steps: usize) -> State {
        let dt = duration / steps as f64;
        (0..steps).fold(state, |state, _| params.step(&state, dt))
    }

    fn radius(state: &State) -> f64 {
        state.x.hypot(state.y)
    }

    #[test]
    fn a_mode_circle_closes_after_one_period() {
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let modes = params.mode_frequencies().unwrap();
            for lambda in [modes.cyclotron, modes.magnetron] {
                let start = on_circle(1.3, lambda);
                let end = evolve(&params, start, TAU / lambda.abs(), 2000);
                assert_close(end.x, start.x, 1e-9);
                assert_close(end.y, start.y, 1e-9);
                assert_close(end.vx, start.vx, 1e-9);
                assert_close(end.vy, start.vy, 1e-9);
            }
        }
    }

    #[test]
    fn a_mode_circle_turns_in_the_direction_of_its_frequency() {
        // After a quarter period the particle is at (0, r) if lambda > 0 and at
        // (0, -r) if lambda < 0.
        let params = Params {
            omega_c: 1.0,
            omega0_sq: 0.3,
            gamma: 0.0,
        };
        let modes = params.mode_frequencies().unwrap();
        for lambda in [modes.cyclotron, modes.magnetron] {
            let end = evolve(
                &params,
                on_circle(1.3, lambda),
                0.25 * TAU / lambda.abs(),
                500,
            );
            assert_close(end.x, 0.0, 1e-9);
            assert_close(end.y, 1.3 * lambda.signum(), 1e-9);
        }
    }

    #[test]
    fn radius_of_a_mode_circle_does_not_drift_over_many_periods() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.0,
        };
        let modes = params.mode_frequencies().unwrap();
        for lambda in [modes.cyclotron, modes.magnetron] {
            // 100 periods at 200 steps per period.
            let end = evolve(
                &params,
                on_circle(1.0, lambda),
                100.0 * TAU / lambda.abs(),
                20_000,
            );
            assert_close(radius(&end), 1.0, 1e-6);
        }
    }

    #[test]
    fn halving_the_timestep_cuts_the_error_sixteenfold() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.0,
        };
        let lambda = params.mode_frequencies().unwrap().cyclotron;
        let start = on_circle(1.0, lambda);
        let error = |steps| {
            let end = evolve(&params, start, TAU / lambda.abs(), steps);
            (end.x - start.x).hypot(end.y - start.y)
        };
        let ratio = error(50) / error(100);
        assert!((14.0..18.0).contains(&ratio), "error ratio was {ratio}");
    }

    #[test]
    fn particle_runs_away_when_the_trap_is_unbound() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -1.0,
            gamma: 0.0,
        };
        assert!(!params.is_bound());
        let start = State {
            x: 1.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
        };
        let end = evolve(&params, start, 10.0, 1000);
        assert!(radius(&end) > 100.0);
    }

    #[test]
    fn free_particle_with_drag_slows_exponentially() {
        // With no field and no trap: v(t) = v0 exp(-gamma t) and
        // x(t) = v0 (1 - exp(-gamma t)) / gamma.
        let params = Params {
            omega_c: 0.0,
            omega0_sq: 0.0,
            gamma: 0.5,
        };
        let start = State {
            x: 0.0,
            y: 0.0,
            vx: 2.0,
            vy: 0.0,
        };
        let end = evolve(&params, start, 3.0, 300);
        let decay = (-0.5_f64 * 3.0).exp();
        assert_close(end.vx, 2.0 * decay, 1e-9);
        assert_close(end.x, 2.0 * (1.0 - decay) / 0.5, 1e-9);
        assert_close(end.y, 0.0, 1e-12);
    }

    #[test]
    fn drag_shrinks_the_cyclotron_orbit_and_grows_the_magnetron_orbit() {
        // For k < 0 the magnetron mode has negative energy, so losing energy
        // to drag makes its radius grow.
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.01,
        };
        let modes = params.mode_frequencies().unwrap();
        let cyclotron = evolve(&params, on_circle(1.0, modes.cyclotron), 50.0, 5000);
        let magnetron = evolve(&params, on_circle(1.0, modes.magnetron), 50.0, 5000);
        assert!(radius(&cyclotron) < 0.9);
        assert!(radius(&magnetron) > 1.1);
    }
}
