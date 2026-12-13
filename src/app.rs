//! The application: the running simulation, its controls, views of it in the
//! lab frame and the rotating frame, and plots of its conserved quantities.

use std::collections::VecDeque;
use std::f64::consts::PI;
use std::ops::RangeInclusive;

use eframe::egui;
use egui_plot::{Line, Plot};

use crate::physics::{ModeAmplitude, ModeVectors, Params, State, in_rotated_frame};

/// Fixed timestep in simulation time units, independent of the field slider.
const DT: f64 = 0.01;
/// Simulated time that passes per second of real time.
const TIME_SCALE: f64 = 6.0;
/// Longest real time, in seconds, that one frame may advance the simulation.
/// Keeps the particle from jumping after the window has been hidden.
const MAX_FRAME_SECONDS: f64 = 0.1;

/// A sample is recorded once every this many timesteps.
const STEPS_PER_SAMPLE: u64 = 2;
/// Number of samples kept, for the trails and the plots.
const HISTORY_CAPACITY: usize = 4000;
/// Number of trail points drawn with one opacity.
const TRAIL_CHUNK: usize = 64;

/// Distance from the trap axis to the nearest edge of the view, in simulation
/// length units.
const VIEW_HALF_EXTENT: f32 = 2.0;
/// The simulation stops once the particle is this far from the trap axis,
/// which is just beyond the corners of a square view.
const ESCAPE_RADIUS: f64 = 3.0;

const OMEGA_C_RANGE: RangeInclusive<f64> = 0.0..=2.0;
const OMEGA0_SQ_RANGE: RangeInclusive<f64> = -0.5..=0.5;
const GAMMA_RANGE: RangeInclusive<f64> = 0.0..=0.2;
const CYCLOTRON_RADIUS_RANGE: RangeInclusive<f64> = 0.0..=0.6;
const MAGNETRON_RADIUS_RANGE: RangeInclusive<f64> = 0.0..=1.2;

/// Gap between a view and the edge of its half of the window, in points.
const VIEW_MARGIN: f32 = 4.0;

const TRAIL_COLOR: egui::Color32 = egui::Color32::from_rgb(80, 160, 255);
const CYCLOTRON_COLOR: egui::Color32 = egui::Color32::from_rgb(110, 210, 120);
const MAGNETRON_COLOR: egui::Color32 = egui::Color32::from_rgb(235, 110, 200);
const CANONICAL_COLOR: egui::Color32 = egui::Color32::from_rgb(240, 200, 80);
const MECHANICAL_COLOR: egui::Color32 = egui::Color32::from_rgb(120, 200, 230);
const ENERGY_COLOR: egui::Color32 = egui::Color32::from_rgb(240, 130, 90);

/// Height of the strip of plots under the views, in points.
const PLOT_PANEL_HEIGHT: f32 = 200.0;
const PARTICLE_RADIUS: f32 = 5.0;

/// Text size in the top bar, in points. The guide links that `index.html`
/// lays over the left end of the bar use the same size.
const TOP_BAR_FONT_SIZE: f32 = 16.0;

/// The particle at one recorded moment.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sample {
    /// Simulated time since the last reset.
    time: f64,
    /// Position in the lab frame.
    lab: (f64, f64),
    /// Position in the rotating frame.
    rotating: (f64, f64),
    /// Energy per unit mass.
    energy: f64,
    /// Canonical angular momentum per unit mass, `p_phi / m`.
    canonical_angular_momentum: f64,
    /// Mechanical angular momentum per unit mass, `r^2 dphi/dt`.
    mechanical_angular_momentum: f64,
}

pub struct App {
    params: Params,
    /// Radius of the cyclotron mode at reset.
    cyclotron_radius: f64,
    /// Radius of the magnetron mode at reset.
    magnetron_radius: f64,
    state: State,
    /// Simulated time since the last reset.
    time: f64,
    /// Angle of the rotating frame's axes from the lab axes, in radians.
    /// The frame turns at `-omega_c / 2` and is aligned with the lab at reset.
    frame_angle: f64,
    /// Timesteps taken since the last reset.
    steps: u64,
    /// Simulated time that is due but shorter than one timestep.
    pending_time: f64,
    running: bool,
    /// Set once the particle has passed [`ESCAPE_RADIUS`]. Cleared by a reset.
    escaped: bool,
    /// Recent samples, oldest first.
    history: VecDeque<Sample>,
}

impl Default for App {
    fn default() -> Self {
        let params = Params {
            omega_c: 1.0,
            omega0_sq: -0.1,
            gamma: 0.0,
        };
        let cyclotron_radius = 0.3;
        let magnetron_radius = 1.0;
        let mut app = Self {
            params,
            cyclotron_radius,
            magnetron_radius,
            state: initial_state(&params, cyclotron_radius, magnetron_radius),
            time: 0.0,
            frame_angle: 0.0,
            steps: 0,
            pending_time: 0.0,
            running: true,
            escaped: false,
            history: VecDeque::with_capacity(HISTORY_CAPACITY),
        };
        app.reset();
        app
    }
}

/// The state with the given mode radii, both modes starting on the +x axis.
///
/// An unbound trap has no modes, so there the particle starts at rest at the
/// same position, `x = cyclotron_radius + magnetron_radius`.
fn initial_state(params: &Params, cyclotron_radius: f64, magnetron_radius: f64) -> State {
    let cyclotron = ModeAmplitude {
        radius: cyclotron_radius,
        phase: 0.0,
    };
    let magnetron = ModeAmplitude {
        radius: magnetron_radius,
        phase: 0.0,
    };
    params
        .state_from_modes(cyclotron, magnetron)
        .unwrap_or(State {
            x: cyclotron_radius + magnetron_radius,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
        })
}

/// A plot against simulated time that always shows the whole history. Zero is
/// kept in view so that a constant quantity draws as a flat line.
fn time_plot(id: &str) -> Plot<'_> {
    Plot::new(id)
        .x_axis_label("time")
        .include_y(0.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
}

/// Stability at the current settings. The mode decomposition still uses
/// the undamped criterion even when drag destabilizes the orbit.
#[derive(Debug, PartialEq)]
enum Stability {
    Bound,
    InsufficientField,
    DragUnstable,
    NoTrap,
}

fn stability(params: &Params) -> Stability {
    if params.omega0_sq == 0.0 && params.omega_c == 0.0 {
        Stability::NoTrap
    } else if !params.is_bound() {
        Stability::InsufficientField
    } else if params.omega0_sq < 0.0 && params.gamma > 0.0 {
        Stability::DragUnstable
    } else {
        Stability::Bound
    }
}

fn subscript_format(body: &egui::TextFormat) -> egui::TextFormat {
    let size = body.font_id.size;
    let mut script = egui::TextFormat::simple(egui::FontId::proportional(size * 0.7), body.color);
    script.line_height = Some(size * 0.55);
    script
}

/// Typeset a frequency with a lowered index and an optional stacked square.
fn frequency_label(ui: &mut egui::Ui, title: &str, index: char, squared: bool, rhs: &str) {
    let mut font = egui::TextStyle::Body.resolve(ui.style());
    let color = ui.visuals().text_color();
    let mut label = egui::text::LayoutJob::default();
    label.append(title, 0.0, egui::TextFormat::simple(font.clone(), color));
    font.size += 2.0;
    let body = egui::TextFormat::simple(font, color);
    let mut script = subscript_format(&body);
    label.append("\nω", 0.0, body.clone());
    label.append(&index.to_string(), 0.5, script.clone());
    if squared {
        let width = ui.fonts_mut(|fonts| fonts.glyph_width(&script.font_id, index));
        script.valign = egui::Align::TOP;
        label.append("2", -width, script);
    }
    label.append(&format!(" = {rhs}"), 0.0, body);
    ui.label(label);
}

/// Draws a vertical mark on a horizontal slider at `fraction` of the way along
/// its rail. `slider` is the response from adding the slider.
fn mark_slider(ui: &egui::Ui, slider: &egui::Response, fraction: f32, color: egui::Color32) {
    // The handle's centre travels the rail's width less one handle radius at
    // each end. This mirrors egui's own slider layout.
    let handle_radius = ui.spacing().interact_size.y / 2.5;
    let left = slider.rect.left() + handle_radius;
    let right = slider.rect.left() + ui.spacing().slider_width - handle_radius;
    let x = egui::lerp(left..=right, fraction);
    ui.painter()
        .vline(x, slider.rect.y_range(), egui::Stroke::new(2.0, color));
}

impl App {
    /// Creates the app and fixes its theme to dark, whatever the system or
    /// browser prefers.
    pub fn new(creation_context: &eframe::CreationContext<'_>) -> Self {
        creation_context.egui_ctx.set_theme(egui::Theme::Dark);
        Self::default()
    }

    /// Restore the opening settings and orbit without changing playback.
    fn restore_defaults(&mut self) {
        *self = Self {
            running: self.running,
            ..Self::default()
        };
    }

    /// Returns the particle to its initial state and clears the history.
    fn reset(&mut self) {
        self.state = initial_state(&self.params, self.cyclotron_radius, self.magnetron_radius);
        self.escaped = false;
        self.time = 0.0;
        self.frame_angle = 0.0;
        self.steps = 0;
        self.pending_time = 0.0;
        self.history.clear();
        self.history.push_back(self.current_sample());
    }

    /// The particle's present cyclotron and magnetron vectors as seen in the
    /// rotating frame, or `None` if the trap is unbound.
    fn mode_vectors_in_rotating_frame(&self) -> Option<ModeVectors> {
        let lab = self.params.mode_vectors(&self.state)?;
        Some(ModeVectors {
            cyclotron: in_rotated_frame(lab.cyclotron, self.frame_angle),
            magnetron: in_rotated_frame(lab.magnetron, self.frame_angle),
        })
    }

    /// The particle as it is now.
    fn current_sample(&self) -> Sample {
        Sample {
            time: self.time,
            lab: (self.state.x, self.state.y),
            rotating: self.state.position_in_rotated_frame(self.frame_angle),
            energy: self.params.energy(&self.state),
            canonical_angular_momentum: self.params.canonical_angular_momentum(&self.state),
            mechanical_angular_momentum: self.state.mechanical_angular_momentum(),
        }
    }

    /// The recorded history of one quantity as `[time, value]` pairs.
    fn series(&self, value: impl Fn(&Sample) -> f64) -> Vec<[f64; 2]> {
        self.history
            .iter()
            .map(|sample| [sample.time, value(sample)])
            .collect()
    }

    /// Advances the simulation by `duration` of simulated time, in whole
    /// timesteps. Any remainder carries over to the next call.
    ///
    /// Does nothing once the particle has escaped.
    fn advance(&mut self, duration: f64) {
        if self.escaped {
            return;
        }
        self.pending_time += duration;
        while self.pending_time >= DT {
            self.pending_time -= DT;
            self.state = self.params.step(&self.state, DT);
            self.frame_angle += self.params.rotating_frame_rate() * DT;
            self.steps += 1;
            self.time = self.steps as f64 * DT;

            if self.steps.is_multiple_of(STEPS_PER_SAMPLE) {
                if self.history.len() == HISTORY_CAPACITY {
                    self.history.pop_front();
                }
                self.history.push_back(self.current_sample());
            }

            if self.state.radius() > ESCAPE_RADIUS {
                self.escaped = true;
                self.pending_time = 0.0;
                break;
            }
        }
    }

    /// The rotating axes advance half a turn per free cyclotron period.
    /// Their accumulated angle accounts for field changes since reset.
    fn cyclotron_periods(&self) -> f64 {
        self.frame_angle.abs() / PI
    }

    /// The top bar: Pause and Reset at the right end, with the clock to their
    /// left. The left end stays empty for the web page's guide links.
    fn controls(&mut self, ui: &mut egui::Ui) {
        let text = |string: &str| egui::RichText::new(string).size(TOP_BAR_FONT_SIZE);
        // Items are added right to left, so the first one sits at the edge.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(text("Reset")).clicked() {
                self.reset();
            }
            let label = if self.running { "Pause" } else { "Play" };
            if ui.button(text(label)).clicked() {
                self.running = !self.running;
            }
            ui.separator();
            ui.label(text("cyclotron periods"));
            ui.label(text(&format!("{:.1}", self.cyclotron_periods())).monospace());
            ui.separator();
            ui.label(text(&format!("t = {:.2}", self.time)).monospace());
            if self.escaped {
                ui.separator();
                ui.label(
                    text("The particle left the trap. Press Reset.")
                        .color(ui.visuals().error_fg_color),
                );
            }
        });
    }

    /// Sliders for the trap parameters and the initial mode radii.
    fn parameter_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("2D Penning Trap Parameters");
        ui.label("Changes apply to the moving particle.");
        ui.add_space(4.0);

        frequency_label(ui, "Magnetic field B", 'c', false, "qB/m");
        let field_slider =
            ui.add(egui::Slider::new(&mut self.params.omega_c, OMEGA_C_RANGE).fixed_decimals(2));

        ui.add_space(4.0);
        frequency_label(ui, "Trap strength k", '0', true, "k/m");
        ui.add(egui::Slider::new(&mut self.params.omega0_sq, OMEGA0_SQ_RANGE).fixed_decimals(2));
        ui.add_space(4.0);
        let critical = self.params.critical_omega_c();
        if critical > 0.0 {
            let span = OMEGA_C_RANGE.end() - OMEGA_C_RANGE.start();
            let fraction = (critical - OMEGA_C_RANGE.start()) / span;
            let tick_color = ui.visuals().warn_fg_color;
            mark_slider(ui, &field_slider, fraction as f32, tick_color);

            let font = egui::TextStyle::Body.resolve(ui.style());
            let body = egui::TextFormat::simple(font.clone(), ui.visuals().text_color());
            let mut label = egui::text::LayoutJob::default();
            label.append(
                "Hill (k < 0). At γ = 0, trapping requires ω",
                0.0,
                body.clone(),
            );
            label.append("c", 0.5, subscript_format(&body));
            label.append(" above the ", 0.0, body.clone());
            label.append("orange", 0.0, egui::TextFormat::simple(font, tick_color));
            label.append(&format!(" tick (≈ {critical:.3})."), 0.0, body);
            ui.label(label);
        } else if self.params.omega0_sq > 0.0 {
            ui.label("Bowl (k > 0). The trap pulls inward at any B.");
        } else {
            ui.label("Flat potential (k = 0). No radial trap force.");
        }

        ui.add_space(4.0);
        ui.label("Drag \u{03b3} \n F = -\u{03b3}mv");
        ui.add(egui::Slider::new(&mut self.params.gamma, GAMMA_RANGE).fixed_decimals(3));
        ui.add_space(4.0);
        let warning = ui.visuals().warn_fg_color;
        match stability(&self.params) {
            Stability::Bound => {
                ui.label("The motion is bound.");
                if self.params.gamma > 0.0 && self.params.omega0_sq > 0.0 {
                    ui.label("In a bowl, drag shrinks both radii.");
                }
            }
            Stability::InsufficientField => {
                ui.colored_label(
                    warning,
                    "Unstable. The magnetic field is at or below the threshold.",
                );
            }
            Stability::DragUnstable => {
                ui.colored_label(warning, "Unstable with drag. The cyclotron radius shrinks, but the magnetron radius grows.");
            }
            Stability::NoTrap => {
                ui.label(
                    "No confinement. With B = 0 and k = 0, a particle released at rest stays put.",
                );
            }
        }

        ui.separator();
        ui.heading("Initial conditions");
        ui.label("Changes restart the simulation.");
        ui.add_space(4.0);

        ui.colored_label(CYCLOTRON_COLOR, "Cyclotron radius");
        let cyclotron_slider = ui.add(
            egui::Slider::new(&mut self.cyclotron_radius, CYCLOTRON_RADIUS_RANGE).fixed_decimals(2),
        );
        ui.add_space(4.0);
        ui.colored_label(MAGNETRON_COLOR, "Magnetron radius");
        let magnetron_slider = ui.add(
            egui::Slider::new(&mut self.magnetron_radius, MAGNETRON_RADIUS_RANGE).fixed_decimals(2),
        );
        if cyclotron_slider.changed() || magnetron_slider.changed() {
            self.reset();
        }
        if !self.params.is_bound() {
            ui.label("No pair of circular modes. Reset starts the particle at rest.");
        }

        ui.add_space(12.0);
        let button = egui::Button::new("Restore defaults");
        if ui.add_sized([ui.available_width(), 28.0], button).clicked() {
            self.restore_defaults();
        }
    }

    /// Plots angular momentum and energy against time, side by side.
    fn plots(&self, ui: &mut egui::Ui) {
        ui.columns(2, |columns| {
            columns[0].horizontal(|ui| {
                ui.label("Angular momentum per unit mass:");
                ui.colored_label(CANONICAL_COLOR, "canonical, p\u{03c6}/m");
                ui.colored_label(MECHANICAL_COLOR, "mechanical, r\u{00b2} d\u{03c6}/dt");
            });
            time_plot("angular_momentum").show(&mut columns[0], |plot| {
                plot.line(
                    Line::new(
                        "canonical, p\u{03c6}/m",
                        self.series(|sample| sample.canonical_angular_momentum),
                    )
                    .color(CANONICAL_COLOR),
                );
                plot.line(
                    Line::new(
                        "mechanical, r\u{00b2} d\u{03c6}/dt",
                        self.series(|sample| sample.mechanical_angular_momentum),
                    )
                    .color(MECHANICAL_COLOR),
                );
            });

            columns[1].horizontal(|ui| {
                ui.label("Energy per unit mass:");
                ui.colored_label(ENERGY_COLOR, "E/m");
            });
            time_plot("energy").show(&mut columns[1], |plot| {
                plot.line(
                    Line::new("E/m", self.series(|sample| sample.energy)).color(ENERGY_COLOR),
                );
            });
        });
    }

    /// Draws the lab-frame and rotating-frame views, side by side when the
    /// space is wider than it is tall and stacked otherwise.
    fn views(&self, ui: &mut egui::Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::hover());
        let rect = response.rect;
        let (first, second) = if rect.width() >= rect.height() {
            rect.split_left_right_at_fraction(0.5)
        } else {
            rect.split_top_bottom_at_fraction(0.5)
        };

        self.trajectory_view(
            ui,
            &painter,
            first.shrink(VIEW_MARGIN),
            "Lab frame",
            "A fixed camera watches the particle from above.",
            |point| point.lab,
            None,
        );
        self.trajectory_view(
            ui,
            &painter,
            second.shrink(VIEW_MARGIN),
            "Rotating frame",
            if self.params.omega_c == 0.0 {
                "At zero field, this camera stops turning."
            } else {
                "The camera turns clockwise at half the cyclotron frequency."
            },
            |point| point.rotating,
            self.mode_vectors_in_rotating_frame(),
        );
    }

    /// Draws the trap axis, the trail and the particle inside `rect`, taking
    /// each position from `position`.
    ///
    /// If `mode_vectors` is given, also draws the magnetron radius from the
    /// trap axis and the cyclotron radius from its tip to the particle.
    #[expect(clippy::too_many_arguments)]
    fn trajectory_view(
        &self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        rect: egui::Rect,
        title: &str,
        subtitle: &str,
        position: impl Fn(&Sample) -> (f64, f64),
        mode_vectors: Option<ModeVectors>,
    ) {
        let painter = painter.with_clip_rect(rect);
        let center = rect.center();
        let scale = 0.5 * rect.width().min(rect.height()) / VIEW_HALF_EXTENT;
        // Screen y grows downward, so flip it to keep counterclockwise motion
        // counterclockwise on screen.
        let to_screen =
            |(x, y): (f64, f64)| center + egui::vec2(x as f32 * scale, -(y as f32) * scale);

        let axis_stroke = egui::Stroke::new(1.0, ui.visuals().weak_text_color());
        painter.rect_stroke(rect, 0.0, axis_stroke, egui::StrokeKind::Inside);
        painter.hline(rect.x_range(), center.y, axis_stroke);
        painter.vline(center.x, rect.y_range(), axis_stroke);

        // The trail fades from transparent at its oldest point to opaque at
        // the particle. Drawing it in chunks keeps the number of shapes small.
        let points: Vec<egui::Pos2> = self
            .history
            .iter()
            .map(|point| to_screen(position(point)))
            .collect();
        let last = points.len() - 1;
        for start in (0..last).step_by(TRAIL_CHUNK) {
            let end = (start + TRAIL_CHUNK).min(last);
            let opacity = end as f32 / last as f32;
            painter.line(
                points[start..=end].to_vec(),
                egui::Stroke::new(1.5, TRAIL_COLOR.gamma_multiply(opacity)),
            );
        }

        if let Some(vectors) = mode_vectors {
            let axis = to_screen((0.0, 0.0));
            let guiding_center = to_screen(vectors.magnetron);
            let particle = to_screen((
                vectors.magnetron.0 + vectors.cyclotron.0,
                vectors.magnetron.1 + vectors.cyclotron.1,
            ));
            painter.line_segment(
                [axis, guiding_center],
                egui::Stroke::new(2.0, MAGNETRON_COLOR),
            );
            painter.line_segment(
                [guiding_center, particle],
                egui::Stroke::new(2.0, CYCLOTRON_COLOR),
            );
            painter.circle_filled(guiding_center, 3.0, MAGNETRON_COLOR);
        }

        painter.circle_filled(
            to_screen(position(&self.current_sample())),
            PARTICLE_RADIUS,
            ui.visuals().strong_text_color(),
        );

        let title_pos = rect.left_top() + egui::vec2(8.0, 8.0);
        painter.text(
            title_pos,
            egui::Align2::LEFT_TOP,
            title,
            egui::FontId::proportional(16.0),
            ui.visuals().text_color(),
        );
        painter.text(
            title_pos + egui::vec2(0.0, 22.0),
            egui::Align2::LEFT_TOP,
            subtitle,
            egui::FontId::proportional(13.0),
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
        egui::Panel::left("parameters")
            .resizable(false)
            .default_size(260.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.parameter_panel(ui));
            });
        egui::Panel::bottom("plots")
            .resizable(false)
            .exact_size(PLOT_PANEL_HEIGHT)
            .show(ui, |ui| self.plots(ui));
        egui::CentralPanel::default().show(ui, |ui| self.views(ui));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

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
    fn cyclotron_periods_accumulate_at_each_field_strength() {
        let mut app = App::default();
        app.params.omega0_sq = 0.1;
        app.reset();
        app.advance(1.5 * DT);
        assert!((app.cyclotron_periods() - DT / TAU).abs() < 1e-12);

        app.params.omega_c = 0.0;
        app.advance(2.0 * DT);
        assert_eq!(app.time, 3.0 * DT);
        assert!((app.cyclotron_periods() - DT / TAU).abs() < 1e-12);

        app.params.omega_c = 2.0;
        app.advance(2.0 * DT);
        assert!((app.cyclotron_periods() - 5.0 * DT / TAU).abs() < 1e-12);
        app.reset();
        assert_eq!(app.cyclotron_periods(), 0.0);
    }

    #[test]
    fn trail_starts_at_the_particle_and_never_exceeds_its_capacity() {
        let mut app = App::default();
        assert_eq!(app.history.len(), 1);
        assert_eq!(app.history[0].lab, (app.state.x, app.state.y));

        let steps_to_overfill = (HISTORY_CAPACITY as u64 + 10) * STEPS_PER_SAMPLE;
        app.advance(steps_to_overfill as f64 * DT + 0.5 * DT);
        assert_eq!(app.history.len(), HISTORY_CAPACITY);
        assert_eq!(app.history.back().unwrap().lab, (app.state.x, app.state.y));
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
        assert_eq!(app.history.len(), 1);
    }

    #[test]
    fn restore_defaults_resets_settings_and_orbit_but_preserves_playback() {
        let defaults = App::default();
        for running in [false, true] {
            let mut app = App {
                params: Params {
                    omega_c: 0.5,
                    omega0_sq: -0.2,
                    gamma: 0.05,
                },
                cyclotron_radius: 0.5,
                magnetron_radius: 0.8,
                running,
                ..App::default()
            };
            app.reset();
            app.advance(20.0);
            assert!(app.escaped);

            app.restore_defaults();
            assert_eq!(app.running, running);
            assert_eq!(app.params, defaults.params);
            assert_eq!(app.cyclotron_radius, defaults.cyclotron_radius);
            assert_eq!(app.magnetron_radius, defaults.magnetron_radius);
            assert_eq!(app.state, defaults.state);
            assert_eq!(app.history, defaults.history);
            assert_eq!(app.time, 0.0);
            assert_eq!(app.cyclotron_periods(), 0.0);
            assert!(!app.escaped);
        }
    }

    #[test]
    fn reset_uses_the_current_mode_radii() {
        let mut app = App {
            cyclotron_radius: 0.0,
            magnetron_radius: 0.5,
            ..App::default()
        };
        app.reset();
        assert!((app.state.radius() - 0.5).abs() < 1e-12);
        // A pure magnetron circle keeps its radius.
        app.advance(20.0);
        assert!((app.state.radius() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn particle_in_an_unbound_trap_starts_at_rest_and_escapes() {
        let mut app = App::default();
        app.params.omega_c = 0.5 * app.params.critical_omega_c();
        assert_eq!(stability(&app.params), Stability::InsufficientField);
        app.reset();
        assert_eq!(app.state.speed_sq(), 0.0);
        assert!((app.state.x - 1.3).abs() < 1e-12);

        app.advance(200.0);
        assert!(app.escaped);
        assert!(app.state.radius() > ESCAPE_RADIUS);
        assert!(app.state.radius().is_finite());

        let (steps, state) = (app.steps, app.state);
        app.advance(10.0);
        assert_eq!(app.steps, steps);
        assert_eq!(app.state, state);

        app.reset();
        assert!(!app.escaped);
    }

    #[test]
    fn frames_coincide_at_reset() {
        let mut app = App::default();
        app.advance(5.0);
        app.reset();
        assert_eq!(app.frame_angle, 0.0);
        assert_eq!(app.history[0].rotating, app.history[0].lab);
    }

    #[test]
    fn rotating_frame_path_is_an_ellipse_set_by_the_mode_radii() {
        // The two modes counter-rotate at omega', so the distance from the
        // axis swings between |r_m - r_c| and r_m + r_c.
        let mut app = App::default();
        let (inner, outer) = (
            app.magnetron_radius - app.cyclotron_radius,
            app.magnetron_radius + app.cyclotron_radius,
        );
        let period = TAU / app.params.omega_prime().unwrap();
        app.advance(period);

        let radii: Vec<f64> = app
            .history
            .iter()
            .map(|point| point.rotating.0.hypot(point.rotating.1))
            .collect();
        let min = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let max = radii.iter().copied().fold(0.0, f64::max);
        assert!((min - inner).abs() < 1e-3, "inner radius was {min}");
        assert!((max - outer).abs() < 1e-3, "outer radius was {max}");

        // After one period of omega' the ellipse has closed.
        let (start, end) = (app.history[0].rotating, app.current_sample().rotating);
        assert!((end.0 - start.0).hypot(end.1 - start.1) < 1e-2);
    }

    #[test]
    fn rotating_frame_mode_vectors_have_the_slider_radii_and_reach_the_particle() {
        let mut app = App::default();
        app.advance(17.0);
        let vectors = app.mode_vectors_in_rotating_frame().unwrap();
        let length = |(x, y): (f64, f64)| x.hypot(y);
        assert!((length(vectors.cyclotron) - app.cyclotron_radius).abs() < 1e-8);
        assert!((length(vectors.magnetron) - app.magnetron_radius).abs() < 1e-8);

        let particle = app.current_sample().rotating;
        assert!((vectors.magnetron.0 + vectors.cyclotron.0 - particle.0).abs() < 1e-12);
        assert!((vectors.magnetron.1 + vectors.cyclotron.1 - particle.1).abs() < 1e-12);
    }

    #[test]
    fn history_shows_conserved_and_varying_quantities() {
        let mut app = App::default();
        app.advance(60.0);
        let spread = |series: Vec<[f64; 2]>| {
            let values = series.iter().map(|point| point[1]);
            let min = values.clone().fold(f64::INFINITY, f64::min);
            let max = values.fold(f64::NEG_INFINITY, f64::max);
            max - min
        };
        assert!(spread(app.series(|sample| sample.energy)) < 1e-8);
        assert!(spread(app.series(|sample| sample.canonical_angular_momentum)) < 1e-8);
        assert!(spread(app.series(|sample| sample.mechanical_angular_momentum)) > 0.1);
    }

    #[test]
    fn series_pairs_each_value_with_its_sample_time() {
        let mut app = App::default();
        app.advance(1.0);
        let series = app.series(|sample| sample.energy);
        assert_eq!(series.len(), app.history.len());
        assert_eq!(series[0], [0.0, app.history[0].energy]);
        let last = app.history.back().unwrap();
        assert_eq!(*series.last().unwrap(), [last.time, last.energy]);
        assert!(series.windows(2).all(|pair| pair[0][0] < pair[1][0]));
    }

    #[test]
    fn drag_on_a_hill_drains_energy_and_trades_cyclotron_for_magnetron_radius() {
        let mut app = App::default();
        assert!(app.params.omega0_sq < 0.0);
        app.params.gamma = 0.05;
        app.advance(30.0);

        let energy = app.series(|sample| sample.energy);
        assert!(energy.windows(2).all(|pair| pair[1][1] < pair[0][1]));

        let vectors = app.params.mode_vectors(&app.state).unwrap();
        let length = |(x, y): (f64, f64)| x.hypot(y);
        assert!(length(vectors.cyclotron) < 0.5 * app.cyclotron_radius);
        assert!(length(vectors.magnetron) > 1.1 * app.magnetron_radius);
    }

    #[test]
    fn hill_requires_a_field_strictly_above_threshold_without_drag() {
        let mut params = App::default().params;
        params.omega0_sq = -0.25;
        assert_eq!(stability(&params), Stability::InsufficientField);
        params.gamma = 0.05;
        assert_eq!(stability(&params), Stability::InsufficientField);
        params.omega_c = 1.01;
        assert_eq!(stability(&params), Stability::DragUnstable);
        params.gamma = 0.0;
        assert_eq!(stability(&params), Stability::Bound);
    }

    #[test]
    fn flat_potential_needs_a_magnetic_field_for_confinement() {
        for gamma in [0.0, 0.05] {
            let mut params = Params {
                omega_c: 0.0,
                omega0_sq: 0.0,
                gamma,
            };
            assert_eq!(stability(&params), Stability::NoTrap);
            params.omega_c = 1.0;
            assert_eq!(stability(&params), Stability::Bound);
        }
    }

    #[test]
    fn drag_on_a_hill_eventually_pushes_the_particle_out() {
        let mut app = App::default();
        app.params.gamma = *GAMMA_RANGE.end();
        assert!(app.params.is_bound());
        assert_eq!(stability(&app.params), Stability::DragUnstable);
        app.advance(400.0);
        assert!(app.escaped);
    }

    #[test]
    fn drag_in_a_bowl_brings_the_particle_to_the_axis() {
        let mut app = App::default();
        app.params.omega0_sq = 0.1;
        app.params.gamma = *GAMMA_RANGE.end();
        assert_eq!(stability(&app.params), Stability::Bound);
        app.reset();
        app.advance(400.0);
        assert!(!app.escaped);
        assert!(app.state.radius() < 1e-2);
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
