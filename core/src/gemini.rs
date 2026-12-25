//! Google's Gemini Transcribe 1, for files only and only when the user picks it: the sound is sent to Google with the
//! user's own API key (https://ai.google.dev/gemini-api/docs/transcribe).
//!
//! The recording goes up through the Files API as a 16 kHz WAV, then one Interactions request asks for a verbatim
//! transcript with a time for every word. The uploaded copy is deleted from Google as soon as the answer is there.
//! The key travels in a header, never in a URL, and is never logged.

use std::io::Read;
use std::time::Duration;

use serde_json::{json, Value};

use crate::subtitles::Word;

pub const MODEL: &str = "gemini-transcribe-1";
/// Where people create a key.
pub const KEY_PAGE: &str = "https://aistudio.google.com/apikey";
const BASE: &str = "https://generativelanguage.googleapis.com";
/// Longer recordings run in the background at Google and are polled, so no single request stays open for minutes.
const BACKGROUND_ABOVE_SECONDS: f32 = 600.0;

/// What the caller hears while it runs. Returning false stops.
pub enum Step {
    /// 0–1
    Uploading(f32),
    Transcribing,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(20)).timeout_read(Duration::from_secs(600)).build()
}

/// Google's error in plain words.
fn explain(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, r) => {
            let body: Value = r.into_string().ok().and_then(|b| serde_json::from_str(&b).ok()).unwrap_or(Value::Null);
            explain_status(code, &body)
        }
        ureq::Error::Transport(t) => {
            eprintln!("hamsa: gemini: {:?}", t.kind());
            "Can't reach Google. Check your internet connection.".into()
        }
    }
}

fn explain_status(code: u16, body: &Value) -> String {
    let message = body["error"]["message"].as_str().unwrap_or("").trim();
    let bad_key = message.to_ascii_lowercase().contains("api key") || body.to_string().contains("API_KEY_INVALID");
    match code {
        401 => "Google didn't accept the API key. Check it and save it again.".into(),
        400 | 403 if bad_key => "Google didn't accept the API key. Check it and save it again.".into(),
        403 => format!("This API key may not use {MODEL}. {message}").trim().to_string(),
        404 => format!("Google says {MODEL} isn't available for this key. {message}").trim().to_string(),
        429 => "Your Google account has reached its limit for now. Wait a little, or check billing in Google AI Studio.".into(),
        500..=599 => "Google's service has a problem right now. Try again in a few minutes.".into(),
        _ if message.is_empty() => format!("Google answered with an error ({code})."),
        _ => format!("Google: {message}"),
    }
}

fn read_json(r: ureq::Response) -> Result<Value, String> {
    // A transcript of hours with a time per word is large, so not `into_string` (10 MB limit).
    let mut body = Vec::new();
    r.into_reader().read_to_end(&mut body).map_err(|e| format!("The answer from Google was cut off: {e}"))?;
    serde_json::from_slice(&body).map_err(|_| "Google sent an answer Hamsa can't read.".to_string())
}

/// Is this key good for the model? Costs nothing: it only asks for the model's description.
pub fn check_key(key: &str) -> Result<(), String> {
    agent().get(&format!("{BASE}/v1beta/models/{MODEL}")).set("x-goog-api-key", key).call().map(|_| ()).map_err(explain)
}

/// Transcribe 16 kHz mono audio. Errors are sentences for the user; "cancelled" when `on_step` returned false.
pub fn transcribe(key: &str, pcm: &[f32], on_step: &mut dyn FnMut(Step) -> bool) -> Result<Vec<Word>, String> {
    transcribe_at(BASE, key, pcm, on_step)
}

fn transcribe_at(base: &str, key: &str, pcm: &[f32], on_step: &mut dyn FnMut(Step) -> bool) -> Result<Vec<Word>, String> {
    let agent = agent();
    let (name, uri) = upload(base, &agent, key, pcm, on_step)?;
    let result = request(base, &agent, key, &uri, pcm.len() as f32 / 16_000.0, on_step);
    // Whatever happened, don't leave the recording at Google (it would go by itself after 48 hours).
    if let Err(e) = agent.delete(&format!("{base}/v1beta/{name}")).set("x-goog-api-key", key).call() {
        eprintln!("hamsa: gemini: couldn't delete the upload: {}", explain(e));
    }
    result
}

/// Returns the file's name ("files/abc") and URI.
fn upload(
    base: &str,
    agent: &ureq::Agent,
    key: &str,
    pcm: &[f32],
    on_step: &mut dyn FnMut(Step) -> bool,
) -> Result<(String, String), String> {
    if !on_step(Step::Uploading(0.0)) {
        return Err("cancelled".into());
    }
    let mut body = WavReader { pcm, at: 0, on_step, stopped: false };
    let bytes = body.len();
    let start = agent
        .post(&format!("{base}/upload/v1beta/files"))
        .set("x-goog-api-key", key)
        .set("X-Goog-Upload-Protocol", "resumable")
        .set("X-Goog-Upload-Command", "start")
        .set("X-Goog-Upload-Header-Content-Length", &bytes.to_string())
        .set("X-Goog-Upload-Header-Content-Type", "audio/wav")
        .set("Content-Type", "application/json")
        // Not the file's real name: Google has no need for it.
        .send_string(&json!({ "file": { "display_name": "hamsa" } }).to_string())
        .map_err(explain)?;
    let url = start.header("x-goog-upload-url").ok_or("Google didn't accept the upload.")?.to_string();
    let sent = agent
        .post(&url)
        .set("Content-Length", &bytes.to_string())
        .set("X-Goog-Upload-Offset", "0")
        .set("X-Goog-Upload-Command", "upload, finalize")
        .send(&mut body);
    if body.stopped {
        return Err("cancelled".into());
    }
    let mut file = read_json(sent.map_err(explain)?)?["file"].clone();
    let name = file["name"].as_str().ok_or("Google didn't accept the upload.")?.to_string();
    for _ in 0..120 {
        match file["state"].as_str() {
            Some("PROCESSING") => {
                std::thread::sleep(Duration::from_secs(1));
                file = read_json(agent.get(&format!("{base}/v1beta/{name}")).set("x-goog-api-key", key).call().map_err(explain)?)?;
            }
            Some("FAILED") => return Err("Google couldn't read the audio.".into()),
            _ => break,
        }
    }
    let uri = file["uri"].as_str().ok_or("Google didn't accept the upload.")?.to_string();
    Ok((name, uri))
}

fn request_body(uri: &str, background: bool) -> Value {
    json!({
        "model": MODEL,
        "input": [{ "type": "audio", "uri": uri, "mime_type": "audio/wav" }],
        "generation_config": {
            "transcription_config": { "mode": { "type": "verbatim", "timestamp_granularities": ["word"] } }
        },
        // A background job has to be stored to be polled; a direct one is not kept by Google.
        "background": background,
        "store": background,
    })
}

fn request(
    base: &str,
    agent: &ureq::Agent,
    key: &str,
    uri: &str,
    seconds: f32,
    on_step: &mut dyn FnMut(Step) -> bool,
) -> Result<Vec<Word>, String> {
    if !on_step(Step::Transcribing) {
        return Err("cancelled".into());
    }
    let background = seconds > BACKGROUND_ABOVE_SECONDS;
    let mut reply = read_json(
        agent
            .post(&format!("{base}/v1beta/interactions"))
            .set("x-goog-api-key", key)
            .set("Content-Type", "application/json")
            .send_string(&request_body(uri, background).to_string())
            .map_err(explain)?,
    )?;
    let id = reply["id"].as_str().unwrap_or("").trim_start_matches("interactions/").to_string();
    let url = format!("{base}/v1beta/interactions/{id}");
    let mut misses = 0;
    let result = loop {
        match reply["status"].as_str() {
            Some("in_progress" | "queued" | "pending") if !id.is_empty() => {
                for _ in 0..10 {
                    std::thread::sleep(Duration::from_millis(500));
                    if !on_step(Step::Transcribing) {
                        let _ = agent.post(&format!("{url}/cancel")).set("x-goog-api-key", key).call();
                        break;
                    }
                }
                if !on_step(Step::Transcribing) {
                    break Err("cancelled".into());
                }
                match agent.get(&url).set("x-goog-api-key", key).call().map_err(explain).and_then(read_json) {
                    Ok(r) => (reply, misses) = (r, 0),
                    // A short network drop shouldn't lose an hour-long job.
                    Err(e) if misses >= 10 => break Err(e),
                    Err(_) => misses += 1,
                }
            }
            Some("failed" | "cancelled" | "incomplete") => {
                let why = reply["error"]["message"].as_str().unwrap_or("").to_string();
                break Err(format!("Google couldn't transcribe this file. {why}").trim().to_string());
            }
            _ => break words(&reply, seconds),
        }
    };
    if background && !id.is_empty() {
        let _ = agent.delete(&url).set("x-goog-api-key", key).call();
    }
    result
}

/// "12.340s" → 12.34
fn offset(v: &Value) -> Option<f32> {
    v.as_str()?.trim_end_matches('s').parse().ok()
}

/// The timed words in the answer. Where the answer has text but no times, the words are spread over the recording.
fn words(reply: &Value, seconds: f32) -> Result<Vec<Word>, String> {
    let contents: Vec<&Value> = reply["steps"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|s| s["type"] != "user_input")
        .flat_map(|s| s["content"].as_array().into_iter().flatten())
        .chain(reply["outputs"].as_array().into_iter().flatten())
        .collect();
    let mut out = Vec::new();
    for a in contents.iter().flat_map(|c| c["annotations"].as_array().into_iter().flatten()) {
        if let (Some("word_info"), Some(text), Some(start), Some(end)) =
            (a["type"].as_str(), a["text"].as_str(), offset(&a["start_offset"]), offset(&a["end_offset"]))
        {
            if !text.trim().is_empty() {
                out.push(Word { text: text.trim().to_string(), start, end: end.max(start) });
            }
        }
    }
    if out.is_empty() {
        let text: Vec<&str> = contents.iter().filter_map(|c| c["text"].as_str()).collect();
        out = crate::transcribe::spread(&text.join(" "), 0.0, seconds);
    }
    Ok(out)
}

/// The recording as a 16-bit WAV, made while it is being sent.
struct WavReader<'a, 'b> {
    pcm: &'a [f32],
    at: usize,
    on_step: &'b mut dyn FnMut(Step) -> bool,
    stopped: bool,
}

const HEADER: usize = 44;

impl WavReader<'_, '_> {
    fn len(&self) -> usize {
        HEADER + self.pcm.len() * 2
    }
}

impl Read for WavReader<'_, '_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let mut n = 0;
        if self.at < HEADER {
            // The header of an empty recording, with this one's sizes filled in.
            let mut head = crate::llm::asr::wav_bytes(&[]);
            let data = (self.pcm.len() * 2) as u32;
            head[4..8].copy_from_slice(&(36 + data).to_le_bytes());
            head[40..44].copy_from_slice(&data.to_le_bytes());
            n = (HEADER - self.at).min(buf.len());
            buf[..n].copy_from_slice(&head[self.at..self.at + n]);
        } else {
            while n < buf.len() && self.at + n < self.len() {
                let byte = self.at + n - HEADER;
                let s = (self.pcm[byte / 2].clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                buf[n] = s.to_le_bytes()[byte % 2];
                n += 1;
            }
        }
        let (before, total) = (self.at * 100 / self.len(), self.len());
        self.at += n;
        if self.at * 100 / total != before && !(self.on_step)(Step::Uploading(self.at as f32 / total as f32)) {
            self.stopped = true;
            return Err(std::io::Error::other("cancelled"));
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_documented_answer() {
        let reply = json!({
            "id": "interactions/abc123xyz", "status": "completed",
            "steps": [{ "id": "step_001", "type": "model_output", "content": [{ "type": "text", "text": "Hello world", "annotations": [
                { "type": "word_info", "text": "Hello", "speaker": "spk:0", "language_code": "en", "start_offset": "0.100s", "end_offset": "0.400s" },
                { "type": "word_info", "text": "world", "speaker": "spk:0", "language_code": "en", "start_offset": "0.500s", "end_offset": "0.800s" }
            ] }] }]
        });
        let w = words(&reply, 1.0).unwrap();
        assert_eq!(w, [Word { text: "Hello".into(), start: 0.1, end: 0.4 }, Word { text: "world".into(), start: 0.5, end: 0.8 }]);
    }

    #[test]
    fn text_without_times_still_gives_words() {
        let reply = json!({ "status": "completed", "steps": [
            { "type": "user_input", "content": [{ "type": "text", "text": "not this" }] },
            { "type": "model_output", "content": [{ "type": "text", "text": "one two" }] }
        ] });
        let w = words(&reply, 4.0).unwrap();
        assert_eq!(w.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["one", "two"]);
        assert!((w[1].end - 4.0).abs() < 1e-3);
        assert!(words(&json!({ "status": "completed" }), 4.0).unwrap().is_empty());
    }

    #[test]
    fn asks_for_word_times_and_does_not_store_direct_requests() {
        let b = request_body("https://x/files/1", false);
        assert_eq!(b["generation_config"]["transcription_config"]["mode"]["timestamp_granularities"][0], "word");
        assert_eq!((b["store"].as_bool(), b["background"].as_bool()), (Some(false), Some(false)));
        assert_eq!(request_body("u", true)["store"], true);
    }

    #[test]
    fn errors_are_sentences_and_a_bad_key_is_named() {
        let bad = json!({ "error": { "message": "API key not valid. Please pass a valid API key." } });
        assert!(explain_status(400, &bad).contains("didn't accept the API key"));
        assert!(explain_status(429, &Value::Null).contains("limit"));
        assert!(explain_status(503, &Value::Null).contains("Google"));
    }

    /// A stand-in for Google that answers as the docs describe. Returns its address and the requests it got.
    fn pretend_google(polls: usize) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (log, me) = (seen.clone(), base.clone());
        std::thread::spawn(move || {
            let mut left = polls;
            for stream in listener.incoming() {
                let mut stream = BufReader::new(stream.unwrap());
                let (mut first, mut length, mut key) = (String::new(), 0, false);
                stream.read_line(&mut first).unwrap();
                loop {
                    let mut line = String::new();
                    stream.read_line(&mut line).unwrap();
                    let line = line.trim().to_ascii_lowercase();
                    if line.is_empty() {
                        break;
                    }
                    length = line.strip_prefix("content-length: ").map_or(length, |v| v.parse().unwrap());
                    key |= line == "x-goog-api-key: k";
                }
                let mut body = vec![0; length];
                stream.read_exact(&mut body).unwrap();
                let what = first.split(" HTTP").next().unwrap().to_string();
                log.lock().unwrap().push(format!("{what}{} {length}", if key { " key" } else { "" }));
                let done = json!({ "id": "interactions/7", "status": "completed", "steps": [{ "type": "model_output", "content": [
                    { "type": "text", "text": "hi", "annotations": [{ "type": "word_info", "text": "hi", "start_offset": "1.5s", "end_offset": "2s" }] }
                ] }] });
                let busy = json!({ "id": "interactions/7", "status": "in_progress" });
                let file = json!({ "file": { "name": "files/9", "uri": "https://g/files/9", "state": "ACTIVE" } });
                let reply = match what.as_str() {
                    "POST /upload/v1beta/files" => json!({}),
                    "POST /up" => file,
                    "POST /v1beta/interactions" | "GET /v1beta/interactions/7" if left > 0 => {
                        left -= 1;
                        busy
                    }
                    "POST /v1beta/interactions" | "GET /v1beta/interactions/7" => done,
                    _ => json!({}),
                }
                .to_string();
                let out = stream.get_mut();
                let _ = write!(out, "HTTP/1.1 200 OK\r\nx-goog-upload-url: {me}/up\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len());
            }
        });
        (base, seen)
    }

    #[test]
    fn a_short_file_goes_up_comes_back_and_is_deleted() {
        let (base, seen) = pretend_google(0);
        let w = transcribe_at(&base, "k", &[0.0; 16_000], &mut |_| true).unwrap();
        assert_eq!(w, [Word { text: "hi".into(), start: 1.5, end: 2.0 }]);
        let seen = seen.lock().unwrap().iter().map(|s| s.rsplit_once(' ').unwrap().0.to_string()).collect::<Vec<_>>();
        assert_eq!(seen, ["POST /upload/v1beta/files key", "POST /up", "POST /v1beta/interactions key", "DELETE /v1beta/files/9 key"]);
    }

    #[test]
    fn a_long_file_is_polled_and_both_copies_are_deleted() {
        let (base, seen) = pretend_google(1);
        let pcm = vec![0.0; 16_000 * 601];
        assert_eq!(transcribe_at(&base, "k", &pcm, &mut |_| true).unwrap().len(), 1);
        let seen = seen.lock().unwrap();
        assert!(seen[1] == format!("POST /up {}", 44 + pcm.len() * 2), "{seen:?}");
        assert!(seen.iter().any(|s| s.starts_with("GET /v1beta/interactions/7 key")));
        assert!(seen.iter().any(|s| s.starts_with("DELETE /v1beta/interactions/7 key")));
        assert!(seen.last().unwrap().starts_with("DELETE /v1beta/files/9 key"));
    }

    #[test]
    fn cancelling_while_waiting_still_deletes_the_upload() {
        let (base, seen) = pretend_google(1000);
        let mut waits = 0;
        let r = transcribe_at(&base, "k", &[0.0; 1600], &mut |s| {
            waits += matches!(s, Step::Transcribing) as i32;
            waits < 3
        });
        assert_eq!(r, Err("cancelled".into()));
        assert!(seen.lock().unwrap().last().unwrap().starts_with("DELETE /v1beta/files/9"));
    }

    #[test]
    fn the_streamed_wav_is_the_real_wav() {
        let pcm: Vec<f32> = (0..5000).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut ok = |_: Step| true;
        let mut r = WavReader { pcm: &pcm, at: 0, on_step: &mut ok, stopped: false };
        let len = r.len();
        let mut got = Vec::new();
        // An odd buffer size, so samples are split between reads.
        let mut buf = [0u8; 333];
        loop {
            let n = r.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
        }
        assert_eq!(got.len(), len);
        assert!(got == crate::llm::asr::wav_bytes(&pcm));
    }
}
