//! Timed words → captions, SubRip (.srt) files and plain text.

pub use phonon::Word;

/// One subtitle: up to two lines on screen at once.
#[derive(Clone, Debug, PartialEq)]
pub struct Caption {
    /// Seconds from the start of the file.
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// Two lines of 42 characters, on screen for at most this long.
const LINE: usize = 42;
const MAX_CHARS: usize = 2 * LINE;
const MAX_SECONDS: f32 = 6.5;
/// A pause this long always starts a new caption.
const PAUSE: f32 = 0.8;
/// Captions stay up at least this long when there is room before the next one.
const MIN_SECONDS: f32 = 1.0;

fn ends_sentence(word: &str) -> bool {
    word.trim_end_matches(['"', '\'', ')', '”', '’', '»']).ends_with(['.', '!', '?', '…', '؟', '。', '？', '！'])
}

fn ends_clause(word: &str) -> bool {
    word.ends_with([',', ';', ':', '،', '؛'])
}

/// Group words into captions: one per sentence (or stretch between pauses). Short sentences share a caption; long ones
/// are cut into even parts, at a comma where there is one, so no caption is left with a single stray word.
pub fn captions(words: &[Word]) -> Vec<Caption> {
    let mut out: Vec<Caption> = Vec::new();
    let mut from = 0;
    for i in 0..words.len() {
        let next = words.get(i + 1);
        let paused = next.is_none_or(|n| n.start - words[i].end > PAUSE);
        let sentence = ends_sentence(&words[i].text) && length(&words[from..=i]) >= 24;
        if paused || sentence {
            split(&words[from..=i], &mut out);
            from = i + 1;
        }
    }
    // Very short captions stay up a little longer, but never into the next one.
    for k in 0..out.len() {
        let room = out.get(k + 1).map_or(f32::INFINITY, |n| n.start);
        out[k].end = out[k].end.max(out[k].start + MIN_SECONDS).min(room).max(out[k].start);
    }
    out
}

fn length(words: &[Word]) -> usize {
    words.iter().map(|w| w.text.chars().count() + 1).sum::<usize>().saturating_sub(1)
}

fn split(words: &[Word], out: &mut Vec<Caption>) {
    let total = length(words);
    let seconds = words[words.len() - 1].end - words[0].start;
    if words.len() < 2 || (total <= MAX_CHARS && seconds <= MAX_SECONDS) {
        out.push(caption(words));
        return;
    }
    // How many captions it takes, and the word boundary nearest to where the first of them should end.
    let parts = total.div_ceil(MAX_CHARS).max((seconds / MAX_SECONDS).ceil() as usize).max(2);
    let target = (total / parts) as f32;
    let mut done = 0;
    let mut best = (f32::INFINITY, 1);
    for (k, w) in words[..words.len() - 1].iter().enumerate() {
        done += w.text.chars().count() + 1;
        let bonus = if ends_sentence(&w.text) || ends_clause(&w.text) { target * 0.5 } else { 0.0 };
        let too_long = if done > MAX_CHARS + 1 { 1e6 } else { 0.0 };
        let cost = (done as f32 - target).abs() - bonus + too_long;
        if cost < best.0 {
            best = (cost, k + 1);
        }
    }
    split(&words[..best.1], out);
    split(&words[best.1..], out);
}

fn caption(words: &[Word]) -> Caption {
    Caption {
        start: words[0].start,
        end: words[words.len() - 1].end,
        text: words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" "),
    }
}

/// Split a caption that is too long for one line at the space nearest its middle.
fn two_lines(text: &str) -> String {
    let n = text.chars().count();
    if n <= LINE {
        return text.to_string();
    }
    let best = text.char_indices().enumerate().filter(|(_, (_, c))| *c == ' ').min_by_key(|(k, _)| k.abs_diff(n / 2));
    match best {
        Some((_, (at, _))) => format!("{}\n{}", &text[..at], &text[at + 1..]),
        None => text.to_string(),
    }
}

/// "00:01:02,345"
fn stamp(seconds: f32) -> String {
    let ms = (seconds.max(0.0) as f64 * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// "1:02" or "1:02:03", for the screen.
pub fn clock(seconds: f32) -> String {
    let s = seconds.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

pub fn to_srt(captions: &[Caption]) -> String {
    let blocks: Vec<String> = captions
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{}\r\n{} --> {}\r\n{}\r\n", i + 1, stamp(c.start), stamp(c.end), two_lines(&c.text).replace('\n', "\r\n")))
        .collect();
    blocks.join("\r\n")
}

/// Readable paragraphs: a new one after a long pause, or at a sentence end once it is long enough.
pub fn paragraphs(captions: &[Caption]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut last_end = f32::NEG_INFINITY;
    for c in captions {
        let new = out.last().is_none_or(|p| {
            let sentence = ends_sentence(p);
            (sentence && c.start - last_end > 1.5) || (sentence && p.chars().count() > 450) || p.chars().count() > 1200
        });
        if new {
            out.push(c.text.clone());
        } else if let Some(p) = out.last_mut() {
            p.push(' ');
            p.push_str(&c.text);
        }
        last_end = c.end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str, step: f32) -> Vec<Word> {
        text.split(' ')
            .enumerate()
            .map(|(i, t)| Word { text: t.into(), start: i as f32 * step, end: i as f32 * step + step * 0.9 })
            .collect()
    }

    #[test]
    fn sentences_become_captions() {
        let c = captions(&words("This is the first sentence here. And this one is the second sentence.", 0.3));
        assert_eq!(c.iter().map(|c| c.text.as_str()).collect::<Vec<_>>(), ["This is the first sentence here.", "And this one is the second sentence."]);
        assert!((c[1].start - 1.8).abs() < 1e-3);
    }

    #[test]
    fn long_speech_is_cut_to_two_lines_after_a_comma() {
        let c = captions(&words(
            "when we finally arrived at the old house near the river that evening, nobody was there and the door had been left open all night long",
            0.2,
        ));
        assert!(c.iter().all(|c| c.text.chars().count() <= MAX_CHARS), "{c:?}");
        assert!(c[0].text.ends_with("evening,"), "{c:?}");
        assert!(c.iter().all(|c| c.text.split(' ').count() >= 4), "{c:?}");
        let all: Vec<&str> = c.iter().map(|c| c.text.as_str()).collect();
        assert!(all.join(" ").ends_with("all night long"));
    }

    #[test]
    fn a_pause_starts_a_new_caption_and_nothing_overlaps() {
        let mut w = words("hello there my friend how are you", 0.3);
        for x in &mut w[4..] {
            x.start += 3.0;
            x.end += 3.0;
        }
        let c = captions(&w);
        assert_eq!(c.len(), 2);
        assert!(c.windows(2).all(|p| p[0].end <= p[1].start && p[0].start <= p[0].end));
    }

    #[test]
    fn srt_format() {
        let c = [
            Caption { start: 0.5, end: 2.0, text: "Hello.".into() },
            Caption { start: 3661.25, end: 3663.0, text: "A longer caption that needs two lines to be readable.".into() },
        ];
        assert_eq!(
            to_srt(&c),
            "1\r\n00:00:00,500 --> 00:00:02,000\r\nHello.\r\n\r\n2\r\n01:01:01,250 --> 01:01:03,000\r\nA longer caption that needs\r\ntwo lines to be readable.\r\n"
        );
        assert_eq!((clock(65.9), clock(3723.0)), ("1:05".into(), "1:02:03".into()));
    }

    #[test]
    fn arabic_wraps_and_ends_sentences() {
        let c = captions(&words("واش كاين شي حد فالدار دابا؟ لا ما كاين حتى واحد", 0.3));
        assert_eq!(c.len(), 2, "{c:?}");
        let long = "التلفون ديالي طاح وتهرس ليه l'écran وخاصني نصلحو قبل ما نمشي للخدمة غدا";
        let two = two_lines(long);
        assert_eq!(two.lines().count(), 2);
        assert_eq!(two.replace('\n', " "), long);
    }

    #[test]
    fn text_is_grouped_into_paragraphs() {
        let c = [
            Caption { start: 0.0, end: 2.0, text: "One.".into() },
            Caption { start: 2.1, end: 4.0, text: "Two.".into() },
            Caption { start: 9.0, end: 10.0, text: "Three.".into() },
        ];
        assert_eq!(paragraphs(&c), ["One. Two.", "Three."]);
        assert!(captions(&[]).is_empty() && paragraphs(&[]).is_empty() && to_srt(&[]).is_empty());
    }
}
