//! The Transcribe page: choose or drop a file, follow the job, show the captions, save them as .srt or .txt.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use hamsa_core::{gemini, subtitles, transcribe, Caption, FileEngine, FileStage, FileUpdate};
use slint::winit_030::{winit::event::WindowEvent, EventResult, WinitWindowAccessor};
use slint::Model;

use super::*;
use crate::{secret, CaptionRow, FileState};

/// The Transcribe page's number in `AppState.page`.
const PAGE: i32 = 7;

/// What the page keeps between events.
pub struct Files {
    /// Updates from any other job are leftovers of a cancelled one.
    job: Cell<u64>,
    cancel: RefCell<Option<Arc<AtomicBool>>>,
    path: RefCell<Option<PathBuf>>,
    /// Who did the current file, for the summary.
    engine_name: RefCell<String>,
    result: RefCell<Vec<Caption>>,
    rows: Rc<VecModel<CaptionRow>>,
    /// Only one file window at a time.
    picking: Cell<bool>,
}

impl Files {
    pub fn new() -> Self {
        Self {
            job: Cell::new(0),
            cancel: RefCell::new(None),
            path: RefCell::new(None),
            engine_name: RefCell::new(String::new()),
            result: RefCell::new(Vec::new()),
            rows: Rc::new(VecModel::default()),
            picking: Cell::new(false),
        }
    }
}

fn status_line(stage: FileStage, progress: Option<f32>) -> String {
    let what = match stage {
        FileStage::Reading => "Reading the sound",
        FileStage::Uploading => "Sending to Google",
        FileStage::Transcribing => "Transcribing",
    };
    match progress {
        Some(p) => format!("{what}… {:.0} %", p * 100.0),
        None => format!("{what}…"),
    }
}

fn plural(n: usize, one: &str) -> String {
    format!("{n} {one}{}", if n == 1 { "" } else { "s" })
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Bring `rows` in line with `captions`, touching only what changed so the list keeps its scroll position.
fn sync_rows(rows: &VecModel<CaptionRow>, captions: &[Caption]) {
    for (i, c) in captions.iter().enumerate() {
        let row = CaptionRow { time: subtitles::clock(c.start).into(), text: c.text.as_str().into() };
        match rows.row_data(i) {
            Some(old) if old == row => {}
            Some(_) => rows.set_row_data(i, row),
            None => rows.push(row),
        }
    }
    while rows.row_count() > captions.len() {
        rows.remove(rows.row_count() - 1);
    }
}

impl App {
    fn file_state(&self) -> FileState<'_> {
        self.main.global::<FileState>()
    }

    pub(super) fn connect_files(self: &Rc<Self>) {
        let s = self.file_state();
        s.set_captions(ModelRc::from(self.files.rows.clone()));
        s.set_engine((self.settings.borrow().file_engine == "gemini") as i32);
        self.refresh_key();

        let weak = Rc::downgrade(self);
        let with = move |f: &dyn Fn(&Rc<App>)| {
            if let Some(a) = weak.upgrade() {
                f(&a)
            }
        };
        let w = with.clone();
        s.on_choose(move || w(&|a| a.choose_file()));
        let w = with.clone();
        s.on_cancel(move || w(&|a| a.clear_file()));
        let w = with.clone();
        s.on_clear(move || w(&|a| a.clear_file()));
        let w = with.clone();
        s.on_retry(move || w(&|a| {
            let path = a.files.path.borrow().clone();
            if let Some(path) = path {
                a.transcribe_file(path);
            }
        }));
        let w = with.clone();
        s.on_set_engine(move |i| w(&|a| {
            a.settings.borrow_mut().file_engine = if i == 1 { "gemini" } else { "local" }.into();
            store::save_settings(&a.data_dir, &a.settings.borrow());
        }));
        let w = with.clone();
        s.on_copy(move |view| w(&|a| {
            let done = arboard::Clipboard::new().and_then(|mut c| c.set_text(a.file_text(view))).is_ok();
            a.file_state().set_note(if done { "Copied" } else { "Couldn't copy" }.into());
        }));
        let w = with.clone();
        s.on_save(move |view| w(&|a| a.save_file(view)));
        let w = with.clone();
        s.on_save_key(move |key| w(&|a| a.save_key(key.trim())));
        let w = with.clone();
        s.on_remove_key(move || w(&|a| {
            secret::remove(&a.data_dir);
            a.refresh_key();
        }));
        s.on_get_key(|| {
            let _ = std::process::Command::new("explorer").arg(gemini::KEY_PAGE).spawn();
        });

        // Files dropped anywhere on the window.
        let w = with;
        self.main.window().on_winit_window_event(move |_, event| {
            match event {
                WindowEvent::HoveredFile(_) => w(&|a| {
                    a.state().set_page(PAGE);
                    a.file_state().set_dragging(true);
                }),
                WindowEvent::HoveredFileCancelled => w(&|a| a.file_state().set_dragging(false)),
                WindowEvent::DroppedFile(path) => w(&|a| {
                    a.file_state().set_dragging(false);
                    // One at a time: the first of several dropped files is the one that runs.
                    if a.file_state().get_phase() != 1 {
                        a.transcribe_file(path.clone());
                    }
                }),
                _ => {}
            }
            EventResult::Propagate
        });
    }

    fn refresh_key(&self) {
        let key = secret::load(&self.data_dir);
        let s = self.file_state();
        s.set_key_saved(key.is_some());
        s.set_key_error("".into());
        let hint: String = key.map(|k| k.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect()).unwrap_or_default();
        s.set_key_hint(hint.into());
    }

    /// Ask Google whether the key works, then keep it.
    fn save_key(&self, key: &str) {
        let s = self.file_state();
        if key.is_empty() || s.get_key_checking() {
            return;
        }
        s.set_key_checking(true);
        s.set_key_error("".into());
        let key = key.to_string();
        std::thread::spawn(move || {
            let checked = gemini::check_key(&key);
            on_app(move |a| {
                a.file_state().set_key_checking(false);
                match checked.and_then(|()| secret::save(&a.data_dir, &key)) {
                    Ok(()) => a.refresh_key(),
                    Err(e) => a.file_state().set_key_error(e.into()),
                }
            });
        });
    }

    fn choose_file(&self) {
        if self.files.picking.replace(true) {
            return;
        }
        let owner = win::hwnd(self.main.window()).map_or(0, |h| h as isize);
        std::thread::spawn(move || {
            let picked = win::open_file(owner, &hamsa_core::media::EXTENSIONS);
            on_app(move |a| {
                a.files.picking.set(false);
                if let Some(path) = picked {
                    a.transcribe_file(path);
                }
            });
        });
    }

    pub(super) fn transcribe_file(&self, path: PathBuf) {
        self.stop_file();
        let s = self.file_state();
        self.state().set_page(PAGE);
        *self.files.path.borrow_mut() = Some(path.clone());
        s.set_name(file_name(&path).into());
        s.set_note("".into());
        self.files.result.borrow_mut().clear();
        sync_rows(&self.files.rows, &[]);
        let engine = if s.get_engine() == 1 {
            let Some(key) = secret::load(&self.data_dir) else {
                return self.file_failed("Save your Gemini API key first.");
            };
            *self.files.engine_name.borrow_mut() = "Gemini Transcribe".into();
            FileEngine::Gemini(key)
        } else {
            *self.files.engine_name.borrow_mut() = self.state().get_active_name().into();
            FileEngine::Local
        };
        s.set_phase(1);
        self.file_progress(FileStage::Reading, Some(0.0));
        let sink: hamsa_core::Sink = Arc::new(|ev| on_app(move |a| a.handle(ev)));
        let cancel = transcribe::start(self.files.job.get(), path, engine, self.models.clone(), self.prefs.clone(), sink);
        *self.files.cancel.borrow_mut() = Some(cancel);
    }

    /// Stop a running job; whatever it still reports is ignored.
    fn stop_file(&self) {
        if let Some(c) = self.files.cancel.borrow_mut().take() {
            c.store(true, Ordering::SeqCst);
        }
        self.files.job.set(self.files.job.get() + 1);
    }

    fn clear_file(&self) {
        self.stop_file();
        self.files.result.borrow_mut().clear();
        sync_rows(&self.files.rows, &[]);
        self.file_state().set_phase(0);
    }

    fn file_progress(&self, stage: FileStage, progress: Option<f32>) {
        let s = self.file_state();
        s.set_status(status_line(stage, progress).into());
        s.set_progress(progress.unwrap_or(-1.0));
    }

    fn file_failed(&self, why: &str) {
        let s = self.file_state();
        s.set_error(why.into());
        s.set_phase(3);
    }

    pub(super) fn file_update(&self, job: u64, update: FileUpdate) {
        if job != self.files.job.get() {
            return;
        }
        match update {
            FileUpdate::Progress(stage, p) => self.file_progress(stage, p),
            FileUpdate::Partial(captions) => sync_rows(&self.files.rows, &captions),
            FileUpdate::Failed(why) => self.file_failed(&why),
            FileUpdate::Done { captions, seconds } => {
                let words = captions.iter().map(|c| c.text.split_whitespace().count()).sum();
                let summary = [
                    subtitles::clock(seconds),
                    plural(captions.len(), "subtitle"),
                    plural(words, "word"),
                    self.files.engine_name.borrow().clone(),
                ];
                sync_rows(&self.files.rows, &captions);
                let s = self.file_state();
                s.set_paragraphs(strings(subtitles::paragraphs(&captions)));
                s.set_summary(summary.join(" · ").into());
                s.set_phase(2);
                *self.files.result.borrow_mut() = captions;
            }
        }
    }

    /// The whole result: 0 as SubRip subtitles, 1 as paragraphs.
    fn file_text(&self, view: i32) -> String {
        let captions = self.files.result.borrow();
        if view == 0 {
            subtitles::to_srt(&captions)
        } else {
            subtitles::paragraphs(&captions).join("\r\n\r\n") + "\r\n"
        }
    }

    /// Ask where, next to the original by default, then write the file.
    fn save_file(&self, view: i32) {
        let Some(source) = self.files.path.borrow().clone() else { return };
        if self.files.picking.replace(true) {
            return;
        }
        let text = self.file_text(view);
        let extension = if view == 0 { "srt" } else { "txt" };
        let owner = win::hwnd(self.main.window()).map_or(0, |h| h as isize);
        std::thread::spawn(move || {
            let target = win::save_file(owner, &source.with_extension(extension), extension);
            let note = target.map(|t| match std::fs::write(&t, with_bom(&text)) {
                Ok(()) => format!("Saved {}", file_name(&t)),
                Err(e) => format!("Couldn't save: {e}"),
            });
            on_app(move |a| {
                a.files.picking.set(false);
                if let Some(note) = note {
                    a.file_state().set_note(note.into());
                }
            });
        });
    }
}

/// UTF-8 with a byte order mark when there is more than plain ASCII: without it, some Windows players and editors show
/// Arabic and accents as garbage.
fn with_bom(text: &str) -> Vec<u8> {
    let mut out = if text.is_ascii() { Vec::new() } else { vec![0xEF, 0xBB, 0xBF] };
    out.extend_from_slice(text.as_bytes());
    out
}

/// Run `f` on the UI thread.
fn on_app(f: impl FnOnce(&Rc<App>) + Send + 'static) {
    let _ = slint::invoke_from_event_loop(move || {
        let app = APP.with(|a| a.borrow().clone());
        if let Some(app) = app {
            f(&app);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap(start: f32, text: &str) -> Caption {
        Caption { start, end: start + 1.0, text: text.into() }
    }

    #[test]
    fn rows_follow_the_captions() {
        let rows = VecModel::default();
        sync_rows(&rows, &[cap(0.0, "a"), cap(65.0, "b")]);
        assert_eq!((rows.row_count(), rows.row_data(1).unwrap().time.as_str()), (2, "1:05"));
        sync_rows(&rows, &[cap(0.0, "a"), cap(65.0, "b c"), cap(70.0, "d")]);
        assert_eq!((rows.row_count(), rows.row_data(1).unwrap().text.as_str()), (3, "b c"));
        sync_rows(&rows, &[]);
        assert_eq!(rows.row_count(), 0);
    }

    #[test]
    fn labels_and_encoding() {
        assert_eq!(status_line(FileStage::Reading, Some(0.42)), "Reading the sound… 42 %");
        assert_eq!(status_line(FileStage::Transcribing, None), "Transcribing…");
        assert_eq!((plural(1, "word"), plural(2, "word")), ("1 word".into(), "2 words".into()));
        assert_eq!(with_bom("ab"), b"ab");
        assert_eq!(&with_bom("سلام")[..3], [0xEF, 0xBB, 0xBF]);
    }
}
