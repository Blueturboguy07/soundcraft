use super::{SoundApp, Value, bounce, menus};

impl SoundApp {
    /// Run a command; errors go to the status line. Returns the result.
    pub fn run(&mut self, id: &str, params: Value) -> Result<Value, String> {
        if matches!(id, "session.new" | "session.open" | "session.close" | "session.revert") && bounce::refuses_session_switch(self) {
            return Err(self.ui.status.clone());
        }
        if let Some(r) = menus::run_ui_command(self, id, &params) {
            return r;
        }
        if id.starts_with("session.save") || id.starts_with("file.bounce") || id == "track.save_preset" {
            // Third-party plugins keep state the session can't see: store it first.
            self.capture_plugin_states();
        }
        let replacing = matches!(id, "session.new" | "session.open" | "session.close" | "session.revert");
        match self.engine.execute(id, &params) {
            Ok(v) => {
                if replacing {
                    // Note indices and gestures belong to the old session's clips (#443).
                    self.document_replaced();
                }
                if replacing || (id.starts_with("session.save") && !self.engine.is_dirty()) {
                    self.release_autosave(false);
                }
                if id == "app.quit" {
                    self.quit_requested = true;
                }
                if id == "options.scrolling" {
                    // Re-selecting a scrolling mode resumes the playhead follow.
                    self.edit_layout.follow_hold = false;
                }
                if id == "view.zoom_toggle_cancel" && v["canceled"] == true {
                    self.edit_layout.forget_zoom_back();
                }
                if id == "track.clear_clip_indicators" {
                    self.meters.values_mut().chain([&mut self.main_meter]).for_each(|m| m.clip = false);
                }
                Ok(v)
            }
            Err(e) => {
                self.ui.status = e.to_string();
                log::warn!("{id}: {e}");
                note_error(soundcraft_engine::find_command(id).map_or("Command", |c| c.label), &self.ui.status);
                Err(e.to_string())
            }
        }
    }
}

/// Notes an error of the status line for the lines "Also sent" of a bug report (`what` is a fixed label). No name of a
/// track, clip, session or file goes with it: SoundCraft writes those in backticks, before a ": " or before "is too large".
pub(crate) fn note_error(what: &str, error: &str) {
    #[cfg(not(target_arch = "wasm32"))]
    craft_publik::report::message(&format!("{what}: {}", without_names(error)));
    #[cfg(target_arch = "wasm32")]
    let _ = (what, error);
}

#[cfg(not(target_arch = "wasm32"))]
fn without_names(error: &str) -> String {
    let parts: Vec<&str> = error.split('`').collect();
    if parts.len().is_multiple_of(2) {
        return "an error with a name in it".into();
    }
    let text: String = parts.iter().enumerate().map(|(i, part)| if i % 2 == 0 { *part } else { "[name]" }).collect();
    let last = text.rsplit(": ").next().unwrap_or_default();
    last.find("is too large").and_then(|n| last.get(n..)).unwrap_or(last).into()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::without_names;

    #[test]
    fn an_error_in_a_bug_report_has_no_names() {
        for (error, sent) in [
            ("bad parameters for `track.rename`: a track named `Anna Vox` already exists", "a track named [name] already exists"),
            ("Song for Anna.scraft: not a SoundCraft session", "not a SoundCraft session"),
            ("/Users/anna/Song.scraft is too large to open (over 256 MiB)", "is too large to open (over 256 MiB)"),
            ("no track named `Anna`s Vox`", "an error with a name in it"),
            ("unsupported: AAC", "AAC"),
        ] {
            assert_eq!(without_names(error), sent, "{error}");
        }
    }
}
