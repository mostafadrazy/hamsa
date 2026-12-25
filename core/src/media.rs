//! Reads the sound of any audio or video file as 16 kHz mono, with Windows' own decoders (Media Foundation): MP3, M4A,
//! WAV, FLAC, WMA, Ogg, MP4, MOV, MKV, WebM, AVI... whatever this Windows can play. Nothing is bundled for it.

use std::path::Path;

/// What the file picker offers. Other files can still be dropped; Windows says whether it can read them.
pub const EXTENSIONS: [&str; 21] = [
    "mp3", "m4a", "wav", "aac", "flac", "ogg", "oga", "opus", "wma", "amr", "mp4", "m4v", "mov", "mkv", "webm", "avi", "wmv", "3gp",
    "mts", "ts", "mpg",
];

/// The longest recording accepted (it is held in memory, about 230 MB per hour).
pub const MAX_HOURS: f32 = 8.0;
const RATE: usize = 16_000;

/// The file's first audio track as 16 kHz mono. `on_progress` gets 0–1 and returns false to stop.
#[cfg(windows)]
pub fn read_audio(path: &Path, on_progress: &mut dyn FnMut(f32) -> bool) -> Result<Vec<f32>, String> {
    use windows::core::HSTRING;
    use windows::Win32::Media::MediaFoundation::*;
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

    if !path.is_file() {
        return Err("The file can't be found.".into());
    }
    const AUDIO: u32 = MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32;
    const ALL: u32 = MF_SOURCE_READER_ALL_STREAMS.0 as u32;
    const SOURCE: u32 = MF_SOURCE_READER_MEDIASOURCE.0 as u32;
    let unreadable = |e: windows::core::Error| {
        eprintln!("hamsa: media: {e}");
        "Windows can't read this file. It may be damaged, or in a format this PC has no decoder for. Try converting it to MP3 or MP4.".to_string()
    };

    unsafe {
        // Already initialised is fine; the worker thread that calls this ends right after.
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        MFStartup(MF_VERSION, MFSTARTUP_LITE).map_err(unreadable)?;
        struct Shutdown;
        impl Drop for Shutdown {
            fn drop(&mut self) {
                unsafe {
                    let _ = MFShutdown();
                }
            }
        }
        let _shutdown = Shutdown;

        // Windows decodes Opus but has no reader for .ogg files, which is what voice messages are. Repackage those.
        let repackaged = ogg_opus_to_webm(path)?;
        let path = repackaged.as_ref().map_or(path, |t| t.0.as_path());
        let reader = MFCreateSourceReaderFromURL(&HSTRING::from(path.as_os_str()), None).map_err(unreadable)?;
        reader.SetStreamSelection(ALL, false).map_err(unreadable)?;
        reader.SetStreamSelection(AUDIO, true).map_err(|_| "This file has no sound in it.".to_string())?;
        // Length in 100 ns units; some files don't say.
        let length = reader
            .GetPresentationAttribute(SOURCE, &MF_PD_DURATION)
            .ok()
            .and_then(|v| u64::try_from(&v).ok())
            .unwrap_or(0);
        if length as f32 / 1e7 > MAX_HOURS * 3600.0 {
            return Err(format!("This recording is longer than {MAX_HOURS:.0} hours. Split it and try again."));
        }

        let want = MFCreateMediaType().map_err(unreadable)?;
        want.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio).map_err(unreadable)?;
        want.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Float).map_err(unreadable)?;
        reader.SetCurrentMediaType(AUDIO, None, &want).map_err(unreadable)?;
        let format = |r: &IMFSourceReader| -> Result<(usize, usize), windows::core::Error> {
            let t = r.GetCurrentMediaType(AUDIO)?;
            Ok((t.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)?.max(1) as usize, t.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)? as usize))
        };
        let (mut channels, mut rate) = format(&reader).map_err(unreadable)?;
        let mut resampler = Resampler::new(rate)?;
        let mut out: Vec<f32> = Vec::with_capacity((length as usize / 10_000_000 + 1) * RATE);
        let mut mono = Vec::new();
        let mut first = true;
        loop {
            let (mut flags, mut time, mut sample) = (0u32, 0i64, None);
            reader.ReadSample(AUDIO, 0, None, Some(&mut flags), Some(&mut time), Some(&mut sample)).map_err(unreadable)?;
            if flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32 != 0 {
                // Some AAC files only reveal their real rate once decoding starts.
                let (c, r) = format(&reader).map_err(unreadable)?;
                channels = c;
                if r != rate {
                    resampler.finish(&mut out)?;
                    rate = r;
                    resampler = Resampler::new(rate)?;
                }
            }
            if let Some(sample) = sample {
                if first {
                    first = false;
                    // Sound that starts after the picture: keep the gap, so subtitles stay in step with the video.
                    if time > 0 {
                        out.resize((time as f64 / 1e7 * RATE as f64) as usize, 0.0);
                    }
                }
                let buffer = sample.ConvertToContiguousBuffer().map_err(unreadable)?;
                let (mut data, mut len) = (std::ptr::null_mut(), 0u32);
                buffer.Lock(&mut data, None, Some(&mut len)).map_err(unreadable)?;
                let bytes = std::slice::from_raw_parts(data, len as usize);
                mono.clear();
                mono.extend(bytes.chunks_exact(4 * channels).map(|frame| {
                    frame.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).sum::<f32>() / channels as f32
                }));
                let _ = buffer.Unlock();
                resampler.push(&mono, &mut out)?;
                if out.len() as f32 > MAX_HOURS * 3600.0 * RATE as f32 {
                    return Err(format!("This recording is longer than {MAX_HOURS:.0} hours. Split it and try again."));
                }
                let share = if length > 0 { (time as f32 / length as f32).clamp(0.0, 1.0) } else { 0.0 };
                if !on_progress(share) {
                    return Err("cancelled".into());
                }
            }
            if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                break;
            }
        }
        resampler.finish(&mut out)?;
        if out.is_empty() {
            return Err("This file has no sound in it.".into());
        }
        Ok(out)
    }
}

/// A file that is deleted when no longer needed.
struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// If `path` is Opus sound in an Ogg file, copy its packets (nothing is re-encoded) into a temporary WebM file.
fn ogg_opus_to_webm(path: &Path) -> Result<Option<TempFile>, String> {
    use std::io::Read;
    let mut magic = [0u8; 4];
    let is_ogg = std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == b"OggS";
    if !is_ogg {
        return Ok(None);
    }
    let data = std::fs::read(path).map_err(|e| format!("The file can't be read: {e}"))?;
    let packets = ogg_packets(&data);
    if !packets.first().is_some_and(|p| p.starts_with(b"OpusHead") && p.len() >= 19) {
        return Ok(None); // Vorbis or something else: let Windows try
    }
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let temp = TempFile(std::env::temp_dir().join(format!("hamsa-{}-{n}.webm", std::process::id())));
    std::fs::write(&temp.0, webm(&packets)).map_err(|e| format!("Couldn't prepare the file: {e}"))?;
    Ok(Some(temp))
}

/// The packets of the first stream in an Ogg file.
fn ogg_packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut packets = Vec::new();
    let mut open: Vec<u8> = Vec::new();
    let mut serial = None;
    let mut at = 0;
    while let Some(head) = data.get(at..at + 27) {
        if &head[..4] != b"OggS" {
            at += 1; // damaged: look for the next page
            continue;
        }
        let page = u32::from_le_bytes([head[14], head[15], head[16], head[17]]);
        let count = head[26] as usize;
        let Some(sizes) = data.get(at + 27..at + 27 + count) else { break };
        let mut body = at + 27 + count;
        let ours = *serial.get_or_insert(page) == page;
        for &size in sizes {
            let Some(part) = data.get(body..body + size as usize) else { return packets };
            body += size as usize;
            if ours {
                open.extend_from_slice(part);
                if size < 255 {
                    packets.push(std::mem::take(&mut open));
                }
            }
        }
        at = body;
    }
    packets
}

/// How long an Opus packet lasts, in 48 kHz samples (RFC 6716, section 3.1).
fn opus_samples(packet: &[u8]) -> u64 {
    let Some(&toc) = packet.first() else { return 0 };
    let config = toc >> 3;
    let frame = match config {
        0..=11 => [480, 960, 1920, 2880][config as usize % 4],
        12..=15 => [480, 960][config as usize % 2],
        _ => [120, 240, 480, 960][config as usize % 4],
    };
    let frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => packet.get(1).map_or(0, |b| (b & 63) as u64),
    };
    frame * frames
}

/// A minimal WebM file around the packets of an Ogg Opus stream (header and comment packets first).
fn webm(packets: &[Vec<u8>]) -> Vec<u8> {
    fn element(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&(body.len() as u64 | 1 << 56).to_be_bytes()); // size, always in 8 bytes
        out.extend_from_slice(body);
        out
    }
    let int = |id: &[u8], v: u64| element(id, &v.to_be_bytes());
    let head = &packets[0];
    let blocks = &packets[2.min(packets.len())..];
    let total: u64 = blocks.iter().map(|p| opus_samples(p)).sum();

    let ebml = [int(&[0x42, 0x86], 1), int(&[0x42, 0xF7], 1), int(&[0x42, 0xF2], 4), int(&[0x42, 0xF3], 8), element(&[0x42, 0x82], b"webm"), int(&[0x42, 0x87], 4), int(&[0x42, 0x85], 2)].concat();
    let info = [int(&[0x2A, 0xD7, 0xB1], 1_000_000), element(&[0x44, 0x89], &(total as f64 / 48.0).to_be_bytes()), element(&[0x4D, 0x80], b"hamsa"), element(&[0x57, 0x41], b"hamsa")].concat();
    let audio = [element(&[0xB5], &48_000f64.to_be_bytes()), int(&[0x9F], head[9].max(1) as u64)].concat();
    let track = [int(&[0xD7], 1), int(&[0x73, 0xC5], 1), int(&[0x83], 2), element(&[0x86], b"A_OPUS"), element(&[0x63, 0xA2], head), element(&[0xE1], &audio)].concat();

    let mut segment = [element(&[0x15, 0x49, 0xA9, 0x66], &info), element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &track))].concat();
    // Clusters of five seconds; each block says how many milliseconds after its cluster it starts.
    let (mut samples, mut start, mut cluster) = (0u64, 0u64, Vec::new());
    for p in blocks {
        let ms = samples / 48;
        if !cluster.is_empty() && ms - start >= 5000 {
            segment.extend(element(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
            cluster.clear();
        }
        if cluster.is_empty() {
            start = ms;
            cluster = int(&[0xE7], start);
        }
        let mut block = vec![0x81];
        block.extend_from_slice(&((ms - start) as i16).to_be_bytes());
        block.push(0x80);
        block.extend_from_slice(p);
        cluster.extend(element(&[0xA3], &block));
        samples += opus_samples(p);
    }
    segment.extend(element(&[0x1F, 0x43, 0xB6, 0x75], &cluster));
    [element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml), element(&[0x18, 0x53, 0x80, 0x67], &segment)].concat()
}

/// Resamples mono audio to 16 kHz piece by piece, so a long file never sits in memory at its original rate.
struct Resampler {
    inner: Option<rubato::FftFixedIn<f32>>,
    pending: Vec<f32>,
    /// Samples still to drop from the start (the filter's delay), and how many the input is worth in total.
    skip: usize,
    ratio: f64,
    taken: usize,
    given: usize,
}

const BLOCK: usize = 4096;

impl Resampler {
    fn new(rate: usize) -> Result<Self, String> {
        use rubato::Resampler as _;
        if rate == 0 {
            return Err("This file's sound has no sample rate.".into());
        }
        let inner = if rate == RATE {
            None
        } else {
            Some(rubato::FftFixedIn::new(rate, RATE, BLOCK, 2, 1).map_err(|e| e.to_string())?)
        };
        let skip = inner.as_ref().map_or(0, |r| r.output_delay());
        Ok(Self { inner, pending: Vec::new(), skip, ratio: RATE as f64 / rate as f64, taken: 0, given: 0 })
    }

    fn push(&mut self, mono: &[f32], out: &mut Vec<f32>) -> Result<(), String> {
        use rubato::Resampler as _;
        self.taken += mono.len();
        let Some(r) = self.inner.as_mut() else {
            out.extend_from_slice(mono);
            return Ok(());
        };
        self.pending.extend_from_slice(mono);
        let mut at = 0;
        while self.pending.len() - at >= r.input_frames_next() {
            let n = r.input_frames_next();
            let block = r.process(&[&self.pending[at..at + n]], None).map_err(|e| e.to_string())?;
            at += n;
            let drop = self.skip.min(block[0].len());
            self.skip -= drop;
            self.given += block[0].len() - drop;
            out.extend_from_slice(&block[0][drop..]);
        }
        self.pending.drain(..at);
        Ok(())
    }

    /// Push silence through until everything that was put in has come out.
    fn finish(&mut self, out: &mut Vec<f32>) -> Result<(), String> {
        if self.inner.is_none() {
            return Ok(());
        }
        let (total, taken) = ((self.taken as f64 * self.ratio).round() as usize, self.taken);
        while self.given < total {
            self.push(&vec![0.0; BLOCK], out)?;
        }
        out.truncate(out.len() - (self.given - total));
        self.taken = taken;
        self.given = total;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ogg_packets_span_segments_and_pages() {
        let page = |segments: &[u8], body: &[u8]| {
            let mut p = b"OggS".to_vec();
            p.extend_from_slice(&[0; 10]);
            p.extend_from_slice(&7u32.to_le_bytes());
            p.extend_from_slice(&[0; 8]);
            p.push(segments.len() as u8);
            p.extend_from_slice(segments);
            p.extend_from_slice(body);
            p
        };
        let data = [page(&[3, 255], &[1; 258]), page(&[10, 2], &[2; 12])].concat();
        let sizes: Vec<usize> = ogg_packets(&data).iter().map(Vec::len).collect();
        assert_eq!(sizes, [3, 265, 2]);
        // Cut off in the middle: what is complete survives.
        assert_eq!(ogg_packets(&data[..data.len() - 1]).len(), 2);
    }

    #[test]
    fn opus_packet_lengths() {
        assert_eq!(opus_samples(&[1 << 3]), 960); // one 20 ms frame
        assert_eq!(opus_samples(&[(3 << 3) | 1]), 5760); // two 60 ms frames
        assert_eq!(opus_samples(&[(31 << 3) | 3, 3]), 2880); // three 20 ms frames
        assert_eq!(opus_samples(&[]), 0);
    }

    #[test]
    fn resampling_in_pieces_keeps_length_and_pitch() {
        for rate in [8_000usize, 22_050, 44_100, 48_000] {
            let input: Vec<f32> = (0..rate * 2).map(|i| (i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU).sin()).collect();
            let mut r = Resampler::new(rate).unwrap();
            let mut out = Vec::new();
            for piece in input.chunks(777) {
                r.push(piece, &mut out).unwrap();
            }
            r.finish(&mut out).unwrap();
            assert_eq!(out.len(), RATE * 2, "{rate} Hz");
            let mid = &out[RATE / 2..RATE * 3 / 2];
            let crossings = mid.windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
            assert!((438..=442).contains(&crossings), "{rate} Hz: {crossings} Hz out");
        }
    }
}
