//! The application: the running simulation and the lab-frame view of it.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use eframe::egui;

use crate::physics::{ModeAmplitude, Params, State};

/// Simulation timestep, in units of `1 / omega_c`.
const DT: f64 = 0.01;
/// Simulated time that passes per second of real time.
const TIME_SCALE: f64 = 6.0;
/// Longest real time, in seconds, that one frame may advance the simulation.
/// Keeps the particle from jumping after the window has been hidden.
const MAX_FRAME_SECONDS: f64 = 0.1;

/// A trail point is recorded once every this many timesteps.
const STEPS_PER_TRAIL_POINT: u64 = 2;
/// Number of points kept in the trail.
const TRAIL_CAPACITY: usize = 4000;
/// Number of trail points drawn with one opacity.
const TRAIL_CHUNK: usize = 64;

/// Distance from the trap axis to the nearest edge of the view, in simulation
/// length units.
const VIEW_HALF_EXTENT: f32 = 1.6;

const TRAIL_COLOR: egui::Color32 = egui::Color32::from_rgb(80, 160, 255);
const PARTICLE_RADIUS: f32 = 5.0;

pub struct App {
    params: Params,
    state: State,
    /// Simulated time since the last reset.
    time: f64,
    /// Timesteps taken since the last reset.
    steps: u64,
    /// Simulated time that is due but shorter than one timestep.
    pending_time: f64,
    running: bool,
    /// Recent positions `(x, y)`, oldest first.
    trail: VecDeque<(f64, f64)>,
}

impl Default for App {
    fn default() -> Self {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.1,
            gamma: 0.0,
        };
        let mut app = Self {
            params,
            state: initial_state(&params),
            time: 0.0,
            steps: 0,
            pending_time: 0.0,
            running: true,
            trail: VecDeque::with_capacity(TRAIL_CAPACITY),
        };
        app.reset();
        app
    }
}

/// A small cyclotron circle riding on a larger magnetron circle.
fn initial_state(params: &Params) -> State {
    let cyclotron = ModeAmplitude {
        radius: 0.3,
        phase: 0.0,
    };
    let magnetron = ModeAmplitude {
        radius: 1.0,
        phase: 0.0,
    };
    params
        .state_from_modes(cyclotron, magnetron)
        .expect("the default trap is bound")
}

impl App {
    /// Returns the particle to its initial state and clears the trail.
    fn reset(&mut self) {
        self.state = initial_state(&self.params);
        self.time = 0.0;
        self.steps = 0;
        self.pending_time = 0.0;
        self.trail.clear();
        self.trail.push_back((self.state.x, self.state.y));
    }

    /// Advances the simulation by `duration` of simulated time, in whole
    /// timesteps. Any remainder carries over to the next call.
    fn advance(&mut self, duration: f64) {
        self.pending_time += duration;
        while self.pending_time >= DT {
            self.pending_time -= DT;
            self.state = self.params.step(&self.state, DT);
            self.steps += 1;
            self.time = self.steps as f64 * DT;

            if self.steps.is_multiple_of(STEPS_PER_TRAIL_POINT) {
                if self.trail.len() == TRAIL_CAPACITY {
                    self.trail.pop_front();
                }
                self.trail.push_back((self.state.x, self.state.y));
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let label = if self.running { "Pause" } else { "Play" };
            if ui.button(label).clicked() {
                self.running = !self.running;
            }
            if ui.button("Reset").clicked() {
                self.reset();
            }
            ui.separator();
            let cyclotron_periods = self.time * self.params.omega_c / TAU;
            ui.monospace(format!("t = {cyclotron_periods:.1} cyclotron periods"));
        });
    }

    /// Draws the trap axis, the trail and the particle as seen in the lab frame.
    fn lab_frame_view(&self, ui: &mut egui::Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
        let rect = response.rect;
        let center = rect.center();
        let scale = 0.5 * rect.width().min(rect.height()) / VIEW_HALF_EXTENT;
        // Screen y grows downward, so flip it to keep counterclockwise motion
        // counterclockwise on screen.
        let to_screen =
            |(x, y): (f64, f64)| center + egui::vec2(x as f32 * scale, -(y as f32) * scale);

        let axis_stroke = egui::Stroke::new(1.0, ui.visuals().weak_text_color());
        painter.hline(rect.x_range(), center.y, axis_stroke);
        painter.vline(center.x, rect.y_range(), axis_stroke);

        // The trail fades from transparent at its oldest point to opaque at
        // the particle. Drawing it in chunks keeps the number of shapes small.
        let points: Vec<egui::Pos2> = self.trail.iter().copied().map(to_screen).collect();
        let last = points.len() - 1;
        for start in (0..last).step_by(TRAIL_CHUNK) {
            let end = (start + TRAIL_CHUNK).min(last);
            let opacity = end as f32 / last as f32;
            painter.line(
                points[start..=end].to_vec(),
                egui::Stroke::new(1.5, TRAIL_COLOR.gamma_multiply(opacity)),
            );
        }

        painter.circle_filled(
            to_screen((self.state.x, self.state.y)),
            PARTICLE_RADIUS,
            ui.visuals().strong_text_color(),
        );

        painter.text(
            rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            "Lab frame",
            egui::FontId::proportional(16.0),
            ui.visuals().text_color(),
        );
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if self.running {
            let frame_seconds = f64::from(ui.input(|input| input.stable_dt));
            self.advance(frame_seconds.min(MAX_FRAME_SECONDS) * TIME_SCALE);
            ui.ctx().request_repaint();
        }

        egui::Panel::top("controls").show(ui, |ui| self.controls(ui));
        egui::CentralPanel::default().show(ui, |ui| self.lab_frame_view(ui));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advance_takes_whole_timesteps_and_carries_the_remainder() {
        let mut app = App::default();
        app.advance(2.5 * DT);
        assert_eq!(app.steps, 2);
        app.advance(0.6 * DT);
        assert_eq!(app.steps, 3);
        assert!((app.time - 3.0 * DT).abs() < 1e-12);
    }

    #[test]
    fn trail_starts_at_the_particle_and_never_exceeds_its_capacity() {
        let mut app = App::default();
        assert_eq!(app.trail.len(), 1);
        assert_eq!(app.trail[0], (app.state.x, app.state.y));

        let steps_to_overfill = (TRAIL_CAPACITY as u64 + 10) * STEPS_PER_TRAIL_POINT;
        app.advance(steps_to_overfill as f64 * DT + 0.5 * DT);
        assert_eq!(app.trail.len(), TRAIL_CAPACITY);
        assert_eq!(*app.trail.back().unwrap(), (app.state.x, app.state.y));
    }

    #[test]
    fn reset_restores_the_initial_state() {
        let mut app = App::default();
        let start = app.state;
        app.advance(5.0);
        assert_ne!(app.state, start);
        app.reset();
        assert_eq!(app.state, start);
        assert_eq!(app.time, 0.0);
        assert_eq!(app.trail.len(), 1);
    }

    #[test]
    fn default_trajectory_stays_inside_the_view() {
        let mut app = App::default();
        for _ in 0..2000 {
            app.advance(0.1);
            assert!(app.state.radius() < f64::from(VIEW_HALF_EXTENT));
        }
    }
}
