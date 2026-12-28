//! The round "Report a Bug" button of the Edit and the Mix window, in the smallest window the app has.

use egui::{Rect, Shape, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use soundcraft_ui_egui::{MainWindow, Services, SoundApp};

#[test]
fn the_button_is_at_the_top_right_and_covers_nothing() {
    for window in [MainWindow::Edit, MainWindow::Mix] {
        let mut app = SoundApp::new(soundcraft_engine::demo::demo_engine(), None, Services::default());
        app.native_menu_bar = true;
        app.ui.window = window;
        // The harness keeps 8 px free on each side: the window itself is 960 x 600.
        let mut h = Harness::builder().with_size(vec2(976.0, 616.0)).build_ui_state(
            |ui, app: &mut SoundApp| {
                app.logic(&ui.ctx().clone());
                app.ui(ui);
            },
            app,
        );
        h.run_steps(4);
        let button = h.get_by_label("Report a Bug").rect();
        assert!(Rect::from_min_max(pos2(928.0, 8.0), pos2(968.0, 48.0)).contains_rect(button), "{window:?}: {button:?}");
        for shape in &h.output().shapes {
            if let Shape::Text(t) = &shape.shape {
                let seen = t.galley.rect.translate(t.pos.to_vec2()).intersect(shape.clip_rect);
                assert!(!seen.is_positive() || !seen.intersects(button), "{window:?}: {:?} is under the button", t.galley.text());
            }
        }
    }
}
