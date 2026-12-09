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
//! # Normal modes
//!
//! Without drag, and when the motion is bounded, the general solution is a sum
//! of two circular motions about the trap axis. Writing `u = x + i y`:
//!
//! ```text
//! u(t) = r_c exp(i (lambda_c t + theta_c)) + r_m exp(i (lambda_m t + theta_m))
//! ```
//!
//! The first term is the fast cyclotron mode and the second is the slow
//! magnetron (drift) mode. [`Params::state_from_modes`] evaluates this at
//! `t = 0` to give initial conditions, and [`Params::mode_vectors`] splits a
//! state back into the two terms.
//!
//! # Rotating frame
//!
//! In a frame turning at angular velocity `-omega_c / 2`, the Coriolis force
//! cancels the magnetic force and the particle is a 2D isotropic oscillator of
//! frequency `omega'`. There the cyclotron mode turns at `-omega'` and the
//! magnetron mode at `+omega'`, so the path is an ellipse centred on the trap
//! axis. See [`Params::rotating_frame_rate`].
//!
//! # Observables
//!
//! The model has no mass of its own, so energy and angular momentum are given
//! per unit mass:
//!
//! ```text
//! E / m      = (v_x^2 + v_y^2) / 2 + omega_0^2 r^2 / 2
//! l          = x v_y - y v_x                 (mechanical, equal to r^2 dphi/dt)
//! p_phi / m  = l + omega_c r^2 / 2           (canonical)
//! ```
//!
//! Without drag, `E` and `p_phi` are conserved and `l` is not: the magnetic
//! force exerts a torque whenever `r` changes.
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

/// Radius and starting phase of one circular normal mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeAmplitude {
    /// Radius of the mode's circle.
    pub radius: f64,
    /// Angle of the mode's position on its circle at `t = 0`, in radians,
    /// counterclockwise from the +x axis.
    pub phase: f64,
}

/// A state's position split into its two normal-mode parts, as lab-frame
/// vectors `(x, y)`. Their sum is the particle's position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeVectors {
    /// From the centre of the cyclotron circle to the particle. Its length is
    /// the cyclotron radius.
    pub cyclotron: (f64, f64),
    /// From the trap axis to the centre of the cyclotron circle. Its length is
    /// the magnetron radius.
    pub magnetron: (f64, f64),
}

/// The vector `(x, y)` as seen from axes turned counterclockwise by `angle`
/// radians.
pub fn in_rotated_frame((x, y): (f64, f64), angle: f64) -> (f64, f64) {
    let (sin, cos) = angle.sin_cos();
    (x * cos + y * sin, -x * sin + y * cos)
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

    /// The cyclotron frequency the motion must exceed to be bounded,
    /// `2 sqrt(-omega_0^2)`. Zero when `omega_0^2 >= 0`.
    pub fn critical_omega_c(&self) -> f64 {
        2.0 * (-self.omega0_sq).max(0.0).sqrt()
    }

    /// Angular velocity `-omega_c / 2` of the frame in which the magnetic
    /// force drops out. Negative is clockwise.
    pub fn rotating_frame_rate(&self) -> f64 {
        -0.5 * self.omega_c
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

    /// State at `t = 0` of a particle with the given cyclotron and magnetron
    /// mode amplitudes, or `None` if the motion is unbounded.
    ///
    /// The position is the sum of the two modes' positions on their circles.
    /// Each mode contributes a velocity `radius * lambda`, a quarter turn
    /// counterclockwise from its position.
    pub fn state_from_modes(
        &self,
        cyclotron: ModeAmplitude,
        magnetron: ModeAmplitude,
    ) -> Option<State> {
        let frequencies = self.mode_frequencies()?;
        let mut state = State {
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
        };
        for (mode, lambda) in [
            (cyclotron, frequencies.cyclotron),
            (magnetron, frequencies.magnetron),
        ] {
            let (sin, cos) = mode.phase.sin_cos();
            state.x += mode.radius * cos;
            state.y += mode.radius * sin;
            state.vx -= mode.radius * lambda * sin;
            state.vy += mode.radius * lambda * cos;
        }
        Some(state)
    }

    /// Splits `state` into its cyclotron and magnetron parts, or returns
    /// `None` if the motion is unbounded.
    ///
    /// With `u = x + i y`, the cyclotron part is
    /// `(i du/dt + lambda_m u) / (2 omega')` and the magnetron part is the
    /// rest of `u`. This uses the mode frequencies without drag.
    pub fn mode_vectors(&self, state: &State) -> Option<ModeVectors> {
        let omega_prime = self.omega_prime()?;
        let lambda_m = self.mode_frequencies()?.magnetron;
        let cyclotron = (
            (-state.vy + lambda_m * state.x) / (2.0 * omega_prime),
            (state.vx + lambda_m * state.y) / (2.0 * omega_prime),
        );
        let magnetron = (state.x - cyclotron.0, state.y - cyclotron.1);
        Some(ModeVectors {
            cyclotron,
            magnetron,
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

    /// Energy per unit mass, `E / m = v^2 / 2 + omega_0^2 r^2 / 2`.
    ///
    /// The magnetic field does no work, so it does not appear. Conserved
    /// without drag.
    pub fn energy(&self, state: &State) -> f64 {
        0.5 * state.speed_sq() + 0.5 * self.omega0_sq * state.radius_sq()
    }

    /// Canonical angular momentum per unit mass,
    /// `p_phi / m = x v_y - y v_x + omega_c r^2 / 2`.
    ///
    /// Conserved without drag.
    pub fn canonical_angular_momentum(&self, state: &State) -> f64 {
        state.mechanical_angular_momentum() + 0.5 * self.omega_c * state.radius_sq()
    }
}

impl State {
    /// `r^2 = x^2 + y^2`.
    pub fn radius_sq(&self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    /// Distance `r` from the trap axis.
    pub fn radius(&self) -> f64 {
        self.x.hypot(self.y)
    }

    /// Position `(x', y')` in a frame whose axes are turned counterclockwise
    /// by `angle` radians from the lab axes.
    pub fn position_in_rotated_frame(&self, angle: f64) -> (f64, f64) {
        in_rotated_frame((self.x, self.y), angle)
    }

    /// `v^2 = v_x^2 + v_y^2`.
    pub fn speed_sq(&self) -> f64 {
        self.vx * self.vx + self.vy * self.vy
    }

    /// Mechanical angular momentum per unit mass,
    /// `l = x v_y - y v_x = r^2 dphi/dt`.
    ///
    /// Not conserved in a magnetic field, even without drag.
    pub fn mechanical_angular_momentum(&self) -> f64 {
        self.x * self.vy - self.y * self.vx
    }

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
    fn critical_omega_c_separates_bound_from_unbound() {
        let hill = Params {
            omega_c: 1.0,
            omega0_sq: -0.09,
            gamma: 0.0,
        };
        assert_close(hill.critical_omega_c(), 0.6, 1e-12);
        let with_field = |omega_c| Params { omega_c, ..hill };
        assert!(with_field(0.61).is_bound());
        assert!(!with_field(0.59).is_bound());

        let bowl = Params {
            omega0_sq: 0.3,
            ..hill
        };
        assert_eq!(bowl.critical_omega_c(), 0.0);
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
            assert_close(end.radius(), 1.0, 1e-6);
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
        assert!(end.radius() > 100.0);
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
        assert!(cyclotron.radius() < 0.9);
        assert!(magnetron.radius() > 1.1);
    }

    /// A state with both modes excited, so `r` varies along the trajectory.
    fn two_mode_state() -> State {
        State {
            x: 1.0,
            y: 0.0,
            vx: 0.3,
            vy: 0.2,
        }
    }

    /// Smallest and largest value of `observable` along a trajectory.
    fn range_along_trajectory(
        params: &Params,
        mut state: State,
        steps: usize,
        dt: f64,
        observable: impl Fn(&State) -> f64,
    ) -> (f64, f64) {
        let mut min = observable(&state);
        let mut max = min;
        for _ in 0..steps {
            state = params.step(&state, dt);
            min = min.min(observable(&state));
            max = max.max(observable(&state));
        }
        (min, max)
    }

    #[test]
    fn observables_match_hand_computed_values() {
        let params = Params {
            omega_c: 2.0,
            omega0_sq: -0.5,
            gamma: 0.0,
        };
        let state = State {
            x: 3.0,
            y: 4.0,
            vx: 1.0,
            vy: 2.0,
        };
        assert_close(state.radius(), 5.0, 1e-12);
        assert_close(state.radius_sq(), 25.0, 1e-12);
        assert_close(state.speed_sq(), 5.0, 1e-12);
        // l = 3 * 2 - 4 * 1
        assert_close(state.mechanical_angular_momentum(), 2.0, 1e-12);
        // p_phi / m = 2 + (2 / 2) * 25
        assert_close(params.canonical_angular_momentum(&state), 27.0, 1e-12);
        // E / m = 5 / 2 - 0.5 * 25 / 2
        assert_close(params.energy(&state), -3.75, 1e-12);
    }

    #[test]
    fn energy_and_canonical_angular_momentum_are_conserved_without_drag() {
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let (e_min, e_max) =
                range_along_trajectory(&params, two_mode_state(), 20_000, 0.01, |s| {
                    params.energy(s)
                });
            let (p_min, p_max) =
                range_along_trajectory(&params, two_mode_state(), 20_000, 0.01, |s| {
                    params.canonical_angular_momentum(s)
                });
            assert!(e_max - e_min < 1e-9, "energy varied by {}", e_max - e_min);
            assert!(p_max - p_min < 1e-9, "p_phi varied by {}", p_max - p_min);
        }
    }

    #[test]
    fn mechanical_angular_momentum_is_not_conserved() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.0,
        };
        let (l_min, l_max) = range_along_trajectory(&params, two_mode_state(), 20_000, 0.01, |s| {
            s.mechanical_angular_momentum()
        });
        assert!(l_max - l_min > 0.1, "l varied by only {}", l_max - l_min);
    }

    #[test]
    fn mode_circles_have_the_expected_angular_momentum_and_energy() {
        // For a circle of radius r: p_phi / m = +omega' r^2 for the magnetron
        // mode and -omega' r^2 for the cyclotron mode, and E = lambda p_phi.
        let r = 1.3;
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let omega_prime = params.omega_prime().unwrap();
            let modes = params.mode_frequencies().unwrap();
            for (lambda, sign) in [(modes.magnetron, 1.0), (modes.cyclotron, -1.0)] {
                let state = on_circle(r, lambda);
                let p_phi = params.canonical_angular_momentum(&state);
                assert_close(p_phi, sign * omega_prime * r * r, 1e-12);
                assert_close(params.energy(&state), lambda * p_phi, 1e-12);
            }
        }
    }

    #[test]
    fn magnetron_energy_is_negative_on_a_hill_and_positive_in_a_bowl() {
        let energy_of_magnetron_circle = |omega0_sq| {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let lambda = params.mode_frequencies().unwrap().magnetron;
            params.energy(&on_circle(1.0, lambda))
        };
        assert!(energy_of_magnetron_circle(-0.2) < 0.0);
        assert!(energy_of_magnetron_circle(0.3) > 0.0);
    }

    #[test]
    fn drag_removes_energy_at_the_rate_gamma_v_squared() {
        // dE/dt = F_drag . v = -gamma m v^2, checked over one small step.
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.05,
        };
        let state = two_mode_state();
        let dt = 1e-4;
        let rate = (params.energy(&params.step(&state, dt)) - params.energy(&state)) / dt;
        assert_close(rate, -params.gamma * state.speed_sq(), 1e-5);
    }

    const NO_MODE: ModeAmplitude = ModeAmplitude {
        radius: 0.0,
        phase: 0.0,
    };

    fn assert_states_close(actual: &State, expected: &State, tolerance: f64) {
        assert_close(actual.x, expected.x, tolerance);
        assert_close(actual.y, expected.y, tolerance);
        assert_close(actual.vx, expected.vx, tolerance);
        assert_close(actual.vy, expected.vy, tolerance);
    }

    #[test]
    fn a_single_mode_at_zero_phase_starts_on_its_circle_at_the_x_axis() {
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let modes = params.mode_frequencies().unwrap();
            let on_x_axis = ModeAmplitude {
                radius: 1.3,
                phase: 0.0,
            };
            let cyclotron = params.state_from_modes(on_x_axis, NO_MODE).unwrap();
            let magnetron = params.state_from_modes(NO_MODE, on_x_axis).unwrap();
            assert_states_close(&cyclotron, &on_circle(1.3, modes.cyclotron), 1e-12);
            assert_states_close(&magnetron, &on_circle(1.3, modes.magnetron), 1e-12);
        }
    }

    #[test]
    fn phase_rotates_the_starting_point_counterclockwise() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: 0.3,
            gamma: 0.0,
        };
        let lambda = params.mode_frequencies().unwrap().magnetron;
        let quarter_turn = ModeAmplitude {
            radius: 2.0,
            phase: 0.25 * TAU,
        };
        let state = params.state_from_modes(NO_MODE, quarter_turn).unwrap();
        let expected = State {
            x: 0.0,
            y: 2.0,
            vx: -2.0 * lambda,
            vy: 0.0,
        };
        assert_states_close(&state, &expected, 1e-12);
    }

    #[test]
    fn two_modes_superpose_linearly() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.0,
        };
        let cyclotron = ModeAmplitude {
            radius: 0.4,
            phase: 1.1,
        };
        let magnetron = ModeAmplitude {
            radius: 1.5,
            phase: -0.7,
        };
        let both = params.state_from_modes(cyclotron, magnetron).unwrap();
        let fast = params.state_from_modes(cyclotron, NO_MODE).unwrap();
        let slow = params.state_from_modes(NO_MODE, magnetron).unwrap();
        let sum = State {
            x: fast.x + slow.x,
            y: fast.y + slow.y,
            vx: fast.vx + slow.vx,
            vy: fast.vy + slow.vy,
        };
        assert_states_close(&both, &sum, 1e-12);
    }

    #[test]
    fn integration_advances_each_mode_phase_at_its_own_frequency() {
        // The analytic solution at time t is the same pair of modes with each
        // phase advanced by lambda t.
        let duration = 7.0;
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let modes = params.mode_frequencies().unwrap();
            let cyclotron = ModeAmplitude {
                radius: 0.4,
                phase: 1.1,
            };
            let magnetron = ModeAmplitude {
                radius: 1.5,
                phase: -0.7,
            };
            let start = params.state_from_modes(cyclotron, magnetron).unwrap();
            let integrated = evolve(&params, start, duration, 7000);
            let analytic = params
                .state_from_modes(
                    ModeAmplitude {
                        phase: cyclotron.phase + modes.cyclotron * duration,
                        ..cyclotron
                    },
                    ModeAmplitude {
                        phase: magnetron.phase + modes.magnetron * duration,
                        ..magnetron
                    },
                )
                .unwrap();
            assert_states_close(&integrated, &analytic, 1e-9);
        }
    }

    #[test]
    fn mode_radii_set_the_angular_momentum_and_energy() {
        // With actions J_a = omega' r_m^2 and J_b = omega' r_c^2 (per unit
        // mass): p_phi = J_a - J_b and E = lambda_m J_a + |lambda_c| J_b,
        // whatever the phases.
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let omega_prime = params.omega_prime().unwrap();
            let modes = params.mode_frequencies().unwrap();
            let cyclotron = ModeAmplitude {
                radius: 0.4,
                phase: 1.1,
            };
            let magnetron = ModeAmplitude {
                radius: 1.5,
                phase: -0.7,
            };
            let state = params.state_from_modes(cyclotron, magnetron).unwrap();
            let j_a = omega_prime * magnetron.radius * magnetron.radius;
            let j_b = omega_prime * cyclotron.radius * cyclotron.radius;
            assert_close(params.canonical_angular_momentum(&state), j_a - j_b, 1e-12);
            assert_close(
                params.energy(&state),
                modes.magnetron * j_a + modes.cyclotron.abs() * j_b,
                1e-12,
            );
        }
    }

    #[test]
    fn no_mode_state_exists_when_the_trap_is_unbound() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -1.0,
            gamma: 0.0,
        };
        let mode = ModeAmplitude {
            radius: 1.0,
            phase: 0.0,
        };
        assert_eq!(params.state_from_modes(mode, mode), None);
    }

    #[test]
    fn rotated_frame_position_turns_the_opposite_way_to_the_frame() {
        let on_x_axis = State {
            x: 1.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
        };
        // Seen from axes turned a quarter turn counterclockwise, a point on
        // the lab +x axis lies on the -y' axis.
        let (x, y) = on_x_axis.position_in_rotated_frame(0.25 * TAU);
        assert_close(x, 0.0, 1e-12);
        assert_close(y, -1.0, 1e-12);
    }

    #[test]
    fn modes_turn_at_plus_and_minus_omega_prime_in_the_rotating_frame() {
        let duration = 3.0;
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let omega_prime = params.omega_prime().unwrap();
            let modes = params.mode_frequencies().unwrap();
            let frame_angle = params.rotating_frame_rate() * duration;
            for (lambda, rate) in [
                (modes.magnetron, omega_prime),
                (modes.cyclotron, -omega_prime),
            ] {
                let end = evolve(&params, on_circle(1.3, lambda), duration, 3000);
                let (x, y) = end.position_in_rotated_frame(frame_angle);
                assert_close(x, 1.3 * (rate * duration).cos(), 1e-9);
                assert_close(y, 1.3 * (rate * duration).sin(), 1e-9);
            }
        }
    }

    #[test]
    fn mode_vectors_recover_the_amplitudes_a_state_was_built_from() {
        for omega0_sq in [-0.2, 0.3] {
            let params = Params {
                omega_c: 1.0,
                omega0_sq,
                gamma: 0.0,
            };
            let cyclotron = ModeAmplitude {
                radius: 0.4,
                phase: 1.1,
            };
            let magnetron = ModeAmplitude {
                radius: 1.5,
                phase: -0.7,
            };
            let state = params.state_from_modes(cyclotron, magnetron).unwrap();
            let vectors = params.mode_vectors(&state).unwrap();
            for (vector, mode) in [
                (vectors.cyclotron, cyclotron),
                (vectors.magnetron, magnetron),
            ] {
                assert_close(vector.0, mode.radius * mode.phase.cos(), 1e-12);
                assert_close(vector.1, mode.radius * mode.phase.sin(), 1e-12);
            }
            assert_close(vectors.cyclotron.0 + vectors.magnetron.0, state.x, 1e-12);
            assert_close(vectors.cyclotron.1 + vectors.magnetron.1, state.y, 1e-12);
        }
    }

    #[test]
    fn mode_radii_stay_constant_along_a_trajectory() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.2,
            gamma: 0.0,
        };
        let start = params
            .state_from_modes(
                ModeAmplitude {
                    radius: 0.4,
                    phase: 1.1,
                },
                ModeAmplitude {
                    radius: 1.5,
                    phase: -0.7,
                },
            )
            .unwrap();
        let end = evolve(&params, start, 30.0, 3000);
        let vectors = params.mode_vectors(&end).unwrap();
        assert_close(vectors.cyclotron.0.hypot(vectors.cyclotron.1), 0.4, 1e-8);
        assert_close(vectors.magnetron.0.hypot(vectors.magnetron.1), 1.5, 1e-8);
    }

    #[test]
    fn no_mode_vectors_exist_when_the_trap_is_unbound() {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -1.0,
            gamma: 0.0,
        };
        assert_eq!(params.mode_vectors(&on_circle(1.0, 1.0)), None);
    }
}
