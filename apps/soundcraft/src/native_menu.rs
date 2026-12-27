//! macOS system menu bar. All actions use the same menu dispatch as the egui host.
use muda::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use objc2::MainThreadMarker;
use objc2_app_kit::NSApplication;
use soundcraft_ui_egui::{SoundApp, menus};
use std::sync::mpsc::{Receiver, channel};

struct Entry {
    item: CheckMenuItem,
    command: Option<String>,
    path: String,
    enabled: bool,
    checked: bool,
}

pub struct NativeMenu {
    menu: Menu,
    entries: Vec<Entry>,
    events: Receiver<MenuEvent>,
    /// When `sync` last walked the entries; see `SYNC_EVERY`.
    last_sync: Option<std::time::Instant>,
}

/// `sync` walks every menu leaf (~500), so it runs a few times a second rather than every frame,
/// and right after a menu click.
const SYNC_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// [`menus::item_state`], and the rows for the page "Report a Bug" while it covers the app.
fn item_state(app: &SoundApp, path: &str, command: Option<&str>) -> (bool, bool) {
    let (enabled, checked) = menus::item_state(app, path, command);
    (if craft_publik::report::is_open() { command.is_some_and(on_report_page) } else { enabled }, checked)
}

/// The rows that work while the page "Report a Bug" covers the app: Quit, and the four that edit the page's text.
fn on_report_page(command: &str) -> bool {
    matches!(command, "app.quit" | "edit.cut" | "edit.copy" | "edit.paste" | "edit.select_all")
}

/// Gives a click on Edit › Cut, Copy, Paste or Select All to the text of the page "Report a Bug".
fn edit_report_page(ctx: &egui::Context, command: &str) {
    let event = match command {
        "edit.cut" => egui::Event::Cut,
        "edit.copy" => egui::Event::Copy,
        "edit.select_all" => {
            egui::Event::Key { key: egui::Key::A, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::COMMAND }
        }
        "edit.paste" => return ctx.send_viewport_cmd(egui::ViewportCommand::RequestPaste),
        _ => return,
    };
    ctx.input_mut(|i| i.events.push(event));
}

impl NativeMenu {
    /// Called on the UI thread after eframe has created NSApplication.
    pub fn new(app: &SoundApp, ctx: &egui::Context) -> muda::Result<Self> {
        let menu = Menu::new();
        let (tx, events) = channel();
        let mut native = Self { menu, entries: Vec::new(), events, last_sync: None };
        let app_menu = Submenu::new("SoundCraft", true);
        native.add_item(app, &app_menu, "About SoundCraft", "", Some("window.about".into()))?;
        native.add_item(app, &app_menu, "Preferences...", "", Some("setup.preferences".into()))?;
        native.add_item(app, &app_menu, "Session Info", "", Some("window.session_info".into()))?;
        native.add_item(app, &app_menu, "Session Audio Health", "", Some("window.audio_health".into()))?;
        app_menu.append(&PredefinedMenuItem::separator())?;
        app_menu.append(&PredefinedMenuItem::services(None))?;
        app_menu.append(&PredefinedMenuItem::separator())?;
        // muda's own Hide items take ⌘H and ⌥⌘H, which are Heal Separation and Copy to Send.
        app_menu.append(&MenuItem::with_id("hide", "Hide SoundCraft", true, None))?;
        app_menu.append(&MenuItem::with_id("hide_others", "Hide Others", true, None))?;
        app_menu.append(&PredefinedMenuItem::show_all(None))?;
        app_menu.append(&PredefinedMenuItem::separator())?;
        native.add_item(app, &app_menu, "Quit SoundCraft", "", Some("app.quit".into()))?;
        native.menu.append(&app_menu)?;
        let aliases = menus::ui_aliases();
        for root in menus::tree() {
            let submenu = native.add_branch(app, &root, &aliases)?;
            native.menu.append(&submenu)?;
        }
        native.menu.init_for_nsapp();
        let ctx = ctx.clone();
        MenuEvent::set_event_handler(Some(move |event| {
            if tx.send(event).is_ok() {
                ctx.request_repaint();
            }
        }));
        Ok(native)
    }

    fn add_branch(&mut self, app: &SoundApp, node: &menus::MenuNode, aliases: &[(&str, &str)]) -> muda::Result<Submenu> {
        let submenu = Submenu::new(&node.label, true);
        for child in &node.children {
            if child.children.is_empty() {
                self.add_item(app, &submenu, &child.label, &child.path, menus::command_for_path(&child.path, aliases))?;
            } else {
                submenu.append(&self.add_branch(app, child, aliases)?)?;
            }
        }
        Ok(submenu)
    }

    fn add_item(&mut self, app: &SoundApp, parent: &Submenu, label: &str, path: &str, command: Option<String>) -> muda::Result<()> {
        let (enabled, checked) = menus::item_state(app, path, command.as_deref());
        // egui owns keyboard shortcuts, so a key press is dispatched only once.
        let item = CheckMenuItem::new(label, enabled, checked, None);
        parent.append(&item)?;
        self.entries.push(Entry { item, command, path: path.into(), enabled, checked });
        Ok(())
    }

    /// Call it outside `craft_publik::report::behind`, which would take away the events for the report page.
    pub fn process(&mut self, app: &mut SoundApp, ctx: &egui::Context) {
        while let Ok(event) = self.events.try_recv() {
            // A click changes state (and Cocoa flips the item's check mark): sync on the next pass.
            self.last_sync = None;
            if (event.id == "hide" || event.id == "hide_others")
                && let Some(mtm) = MainThreadMarker::new()
            {
                let ns = NSApplication::sharedApplication(mtm);
                if event.id == "hide" { ns.hide(None) } else { ns.hideOtherApplications(None) }
            } else if let Some(entry) = self.entries.iter().find(|e| e.item.id() == &event.id)
                && let Some(command) = &entry.command
                && item_state(app, &entry.path, Some(command)).0
            {
                if craft_publik::report::is_open() && command != "app.quit" {
                    edit_report_page(ctx, command);
                } else if entry.path.is_empty() && (command.starts_with("window.") || command == "setup.preferences") {
                    // Application-menu window entries open their window rather than toggling it.
                    let _ = app.run(command, serde_json::json!({"value": true}));
                } else {
                    menus::invoke_menu(app, command, &entry.path);
                }
            }
        }
    }

    /// Refresh after engine/control changes; avoid touching Cocoa items with unchanged state.
    pub fn sync(&mut self, app: &SoundApp) {
        let now = std::time::Instant::now();
        if self.last_sync.is_some_and(|t| now.duration_since(t) < SYNC_EVERY) {
            return;
        }
        self.last_sync = Some(now);
        for entry in &mut self.entries {
            let (enabled, checked) = item_state(app, &entry.path, entry.command.as_deref());
            if let Some(label) = menus::live_label(app, entry.command.as_deref())
                && entry.item.text() != label
            {
                entry.item.set_text(label);
            }
            if enabled != entry.enabled {
                entry.item.set_enabled(enabled);
                entry.enabled = enabled;
            }
            // Cocoa toggles check items on click, including ordinary command items.
            if checked != entry.checked || entry.item.is_checked() != checked {
                entry.item.set_checked(checked);
                entry.checked = checked;
            }
        }
    }
}

impl Drop for NativeMenu {
    fn drop(&mut self) {
        self.menu.remove_for_nsapp();
        MenuEvent::set_event_handler(None::<fn(MenuEvent)>);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The page "Report a Bug" is one switch for the whole process, so this is the only test here that opens it.
    #[test]
    fn help_opens_the_report_page_and_only_quit_and_text_rows_work_over_it() {
        let mut app = SoundApp::new(soundcraft_engine::demo::demo_engine(), None, Default::default());
        let help = menus::tree().pop().unwrap();
        assert_eq!((help.label.as_str(), help.children[0].label.as_str()), ("Help", "Report a Bug"));
        let path = &help.children[0].path;
        let report = menus::command_for_path(path, &menus::ui_aliases());
        let rows = ["app.quit", "edit.cut", "edit.copy", "edit.paste", "edit.select_all", "session.save_as", "track.new", "window.about"];
        let on = |app: &SoundApp| rows.map(|c| item_state(app, "", Some(c)).0);
        assert!(item_state(&app, path, report.as_deref()).0);
        assert!(on(&app)[6] && on(&app)[7]);

        menus::invoke_menu(&mut app, &report.unwrap(), path);
        assert!(craft_publik::report::is_open());
        assert_eq!(on(&app), [true, true, true, true, true, false, false, false]);
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            for command in rows {
                edit_report_page(ui.ctx(), command);
            }
            let events = ui.input(|i| i.events.clone());
            assert!(matches!(events.as_slice(), [egui::Event::Cut, egui::Event::Copy, egui::Event::Key { key: egui::Key::A, .. }]), "{events:?}");
        });
        output.textures_delta.clear();
        let commands = &output.viewport_output[&egui::ViewportId::ROOT].commands;
        assert!(commands.contains(&egui::ViewportCommand::RequestPaste), "{commands:?}");

        // The question about unsaved work must be seen.
        app.run("track.new", serde_json::json!({})).unwrap();
        menus::invoke_menu(&mut app, "app.quit", "");
        assert!(!app.quit_requested && !craft_publik::report::is_open());
    }
}
