//! Transcribing a file (the Transcribe page): read its sound, turn it into timed words with the speech model in use or
//! with Gemini, and hand back captions. Runs on its own thread and reports through `Event::File`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::gemini;
use crate::dictation::MULTILINGUAL_MODEL;
use crate::subtitles::{captions, Caption, Word};
use crate::{media, AsrModel, Event, Models, PrefsStore, Sink, SpeechBackend, Vocabulary};

const RATE: usize = 16_000;

/// Who does the transcribing.
#[derive(Clone)]
pub enum FileEngine {
    /// The speech model chosen in Settings, on this PC.
    Local,
    /// Google, with this API key.
    Gemini(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileStage {
    Reading,
    Uploading,
    Transcribing,
}

/// What happens to a file. `job` tells the UI which start it belongs to.
#[derive(Clone, Debug)]
pub enum FileUpdate {
    /// 0–1, or None when there is nothing to measure.
    Progress(FileStage, Option<f32>),
    /// The captions so far (local models only).
    Partial(Vec<Caption>),
    Done { captions: Vec<Caption>, seconds: f32 },
    Failed(String),
}

/// Start transcribing `path`. Set the returned flag to stop; nothing more is reported after that.
pub fn start(job: u64, path: PathBuf, engine: FileEngine, models: Arc<Models>, prefs: Arc<PrefsStore>, sink: Sink) -> Arc<AtomicBool> {
    let cancel = Arc::new(AtomicBool::new(false));
    let stop = cancel.clone();
    let spawned = std::thread::Builder::new().name("hamsa-file".into()).spawn({
        let sink = sink.clone();
        move || {
            let send = |u: FileUpdate| {
                if !stop.load(Ordering::SeqCst) {
                    sink(Event::File(job, u));
                }
            };
            let result = run(&path, engine, &models, &prefs, &stop, &send);
            match result {
                Ok((captions, seconds)) => send(FileUpdate::Done { captions, seconds }),
                Err(e) => send(FileUpdate::Failed(e)),
            }
        }
    });
    if spawned.is_err() {
        sink(Event::File(job, FileUpdate::Failed("Couldn't start.".into())));
    }
    cancel
}

/// The dictionary's replacements, without the snippets: a recording that happens to contain a cue is not a command.
fn dictionary_only(prefs: &PrefsStore) -> Vocabulary {
    Vocabulary { snippets: Vec::new(), ..prefs.get().vocabulary }
}

fn finish(words: &[Word], vocabulary: &Vocabulary) -> Vec<Caption> {
    let mut list = captions(words);
    for c in &mut list {
        c.text = vocabulary.apply(&c.text);
    }
    list.retain(|c| !c.text.trim().is_empty());
    list
}

/// `send` ignores updates after a cancel, so a stopped run can end with any error.
pub fn run(
    path: &std::path::Path,
    engine: FileEngine,
    models: &Models,
    prefs: &PrefsStore,
    stop: &AtomicBool,
    send: &dyn Fn(FileUpdate),
) -> Result<(Vec<Caption>, f32), String> {
    let going = || !stop.load(Ordering::SeqCst);
    let backend = match engine {
        FileEngine::Local => Some(models.backend().ok_or("No speech model is ready. Download one in Settings, Models.")?),
        FileEngine::Gemini(_) => None,
    };
    let mut last = -1;
    let mut percent = |stage: FileStage, p: f32| {
        let pct = (p * 100.0) as i32;
        if pct != last {
            last = pct;
            send(FileUpdate::Progress(stage, Some(p)));
        }
    };
    percent(FileStage::Reading, 0.0);
    let pcm = media::read_audio(path, &mut |p| {
        percent(FileStage::Reading, p);
        going()
    })?;
    let seconds = pcm.len() as f32 / RATE as f32;
    let vocabulary = dictionary_only(prefs);

    let words = match (backend, engine) {
        (Some(SpeechBackend::Phonon { id, engine }), _) => {
            send(FileUpdate::Progress(FileStage::Transcribing, Some(0.0)));
            let script = if id == MULTILINGUAL_MODEL { phonon::script_for_language(&prefs.get().language) } else { None };
            let boost = engine.boost(&vocabulary.terms());
            engine.transcribe_words(&pcm, &phonon::Options { script, boost: Some(&boost) }, &mut |words, share| {
                send(FileUpdate::Progress(FileStage::Transcribing, Some(share)));
                send(FileUpdate::Partial(finish(words, &vocabulary)));
                going()
            })
        }
        (Some(SpeechBackend::Llama(model)), _) => darija(models, model, &pcm, &going, &mut |words, share| {
            send(FileUpdate::Progress(FileStage::Transcribing, Some(share)));
            send(FileUpdate::Partial(finish(words, &vocabulary)));
        })?,
        (None, FileEngine::Gemini(key)) => {
            let mut last = None;
            gemini::transcribe(&key, &pcm, &mut |step| {
                let (stage, p) = match step {
                    gemini::Step::Uploading(p) => (FileStage::Uploading, Some(p)),
                    gemini::Step::Transcribing => (FileStage::Transcribing, None),
                };
                if last != Some((stage, p)) {
                    last = Some((stage, p));
                    send(FileUpdate::Progress(stage, p));
                }
                going()
            })?
        }
        (None, FileEngine::Local) => return Err("No speech model is ready.".into()),
    };
    if !going() {
        return Err("cancelled".into());
    }
    let list = finish(&words, &vocabulary);
    if list.is_empty() {
        return Err("No speech was found in this file.".into());
    }
    Ok((list, seconds))
}

/// The Darija models give text without times. The recording is cut at its quiet spots into pieces of a few seconds;
/// each piece's words are spread over the part of it that has sound.
fn darija(
    models: &Models,
    model: AsrModel,
    pcm: &[f32],
    going: &dyn Fn() -> bool,
    on_piece: &mut dyn FnMut(&[Word], f32),
) -> Result<Vec<Word>, String> {
    let mut words = Vec::new();
    let pieces = pieces(pcm);
    let mut failed = 0;
    on_piece(&words, 0.0);
    for (from, to) in &pieces {
        if !going() {
            return Err("cancelled".into());
        }
        match models.asr().transcribe(model, &pcm[*from..*to]) {
            Ok(t) => words.extend(spread(&t.text, *from as f32 / RATE as f32, *to as f32 / RATE as f32)),
            Err(e) => {
                eprintln!("hamsa: {}: {e}", model.name());
                failed += 1;
                // One odd piece (music, noise) is skipped; a helper that never answers is an error.
                if words.is_empty() && failed >= 3 {
                    return Err(format!("{} stopped working: {e}", model.name()));
                }
            }
        }
        on_piece(&words, *to as f32 / pcm.len() as f32);
    }
    if words.is_empty() && failed > 0 {
        return Err(format!("{} couldn't transcribe this file.", model.name()));
    }
    Ok(words)
}

/// Give each word of `text` a share of the time in proportion to its length.
pub(crate) fn spread(text: &str, from: f32, to: f32) -> Vec<Word> {
    let total: usize = text.split_whitespace().map(|w| w.chars().count() + 1).sum();
    let mut at = 0;
    text.split_whitespace()
        .map(|w| {
            let time = |n: usize| from + (to - from) * n as f32 / total as f32;
            let start = time(at);
            at += w.chars().count() + 1;
            Word { text: w.to_string(), start, end: time(at) }
        })
        .collect()
}

/// Parts of the recording with sound, as (start, end) samples: cut at pauses, or at the quietest spot when there is no
/// pause for 12 seconds, with the silence around them removed.
fn pieces(pcm: &[f32]) -> Vec<(usize, usize)> {
    const STEP: usize = RATE / 50; // 20 ms
    const PAUSE: usize = 25; // 0.5 s
    const MIN: usize = 100; // 2 s
    const MAX: usize = 600; // 12 s
    const PAD: usize = 8; // keep 0.16 s around the speech
    let level: Vec<f32> = pcm.chunks(STEP).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
    let mut sorted = level.clone();
    sorted.sort_by(f32::total_cmp);
    let at = |q: f32| sorted.get(((sorted.len() as f32 - 1.0) * q) as usize).copied().unwrap_or(0.0);
    // Between the background and the speech, but never so low that real silence counts as sound.
    let quiet = (at(0.1) + (at(0.9) - at(0.1)) * 0.12).max(0.003);

    let mut out = Vec::new();
    let mut from = 0;
    while from < level.len() {
        // Skip silence.
        if level[from] < quiet {
            from += 1;
            continue;
        }
        let (mut last_sound, mut i) = (from, from);
        while i < level.len() && i - from < MAX {
            if level[i] >= quiet {
                last_sound = i;
            } else if i - last_sound >= PAUSE && last_sound - from >= MIN {
                break;
            }
            i += 1;
        }
        let mut end = last_sound + 1;
        if i - from >= MAX && i < level.len() {
            // No pause: cut at the quietest 0.2 s of the last third.
            let lo = from + MAX * 2 / 3;
            end = (lo..from + MAX - 10).min_by(|&a, &b| level[a..a + 10].iter().sum::<f32>().total_cmp(&level[b..b + 10].iter().sum())).unwrap_or(lo) + 5;
        }
        out.push((from.saturating_sub(PAD) * STEP, ((end + PAD) * STEP).min(pcm.len())));
        from = end;
    }
    // Padding must not make neighbours overlap.
    for k in 1..out.len() {
        if out[k].0 < out[k - 1].1 {
            let mid = (out[k].0 + out[k - 1].1) / 2;
            out[k - 1].1 = mid;
            out[k].0 = mid;
        }
    }
    out
}

/// Developer hook (`HAMSA_BETA_FILE_TEST` = an audio or video file): transcribe it with the active model, print the
/// timings and the SRT. With `HAMSA_BETA_ASR_MODEL` = 0.6b or 1.7b, use that Darija model.
pub fn dev_test(path: &std::path::Path, darija: Option<AsrModel>) {
    let data_dir = crate::data_dir();
    let sink: Sink = Arc::new(|_| {});
    let models = match Models::new(&data_dir, sink) {
        Ok(m) => m,
        Err(e) => return println!("models: {e}"),
    };
    if let Some(m) = darija {
        if !models.set_speech_override(Some(m.id())) {
            return println!("{} is not downloaded", m.name());
        }
    } else {
        models.startup();
        for _ in 0..600 {
            if models.engine().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    let prefs = PrefsStore::load(&data_dir);
    let started = std::time::Instant::now();
    let read = std::cell::Cell::new(None);
    let result = run(path, FileEngine::Local, &models, &prefs, &AtomicBool::new(false), &|u| {
        if matches!(u, FileUpdate::Progress(FileStage::Transcribing, _)) && read.get().is_none() {
            read.set(Some(started.elapsed()));
        }
    });
    match result {
        Ok((list, seconds)) => {
            println!("{seconds:.1} s of sound, read in {:.2?}, done in {:.2?}\n", read.get().unwrap_or_default(), started.elapsed());
            println!("{}", crate::subtitles::to_srt(&list));
        }
        Err(e) => println!("error: {e}"),
    }
    models.llama_host().stop();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_share_the_time_by_length() {
        let w = spread("a bbb", 10.0, 16.0);
        assert_eq!(w.len(), 2);
        assert!((w[0].start - 10.0).abs() < 1e-3 && (w[0].end - 12.0).abs() < 1e-3 && (w[1].end - 16.0).abs() < 1e-3);
        assert!(spread("  ", 0.0, 1.0).is_empty());
    }

    fn tone(seconds: f32) -> Vec<f32> {
        (0..(seconds * RATE as f32) as usize).map(|i| (i as f32 * 0.2).sin() * 0.3).collect()
    }

    #[test]
    fn recordings_are_cut_at_pauses() {
        let mut pcm = vec![0.0; RATE];
        pcm.extend(tone(3.0));
        pcm.extend(vec![0.0; RATE]);
        pcm.extend(tone(4.0));
        let p = pieces(&pcm);
        assert_eq!(p.len(), 2, "{p:?}");
        let s = |n: usize| n as f32 / RATE as f32;
        assert!((s(p[0].0) - 1.0).abs() < 0.3 && (s(p[0].1) - 4.0).abs() < 0.3, "{p:?}");
        assert!((s(p[1].0) - 5.0).abs() < 0.3 && (s(p[1].1) - 9.0).abs() < 0.3, "{p:?}");
    }

    #[test]
    fn speech_without_pauses_is_cut_too_and_nothing_is_lost() {
        let pcm = tone(40.0);
        let p = pieces(&pcm);
        assert!(p.iter().all(|(a, b)| b - a <= 13 * RATE), "{p:?}");
        assert_eq!((p[0].0, p[p.len() - 1].1), (0, pcm.len()));
        assert!(p.windows(2).all(|w| w[0].1 == w[1].0), "{p:?}");
        assert!(pieces(&vec![0.0; RATE * 5]).is_empty());
    }
}
