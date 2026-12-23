//! Audio normalization by `ffmpeg` (any input -> WAV, 16 kHz, mono, signed 16-bit) and duration estimates.
//!
//! The binary is spawned with `-nostdin`, the audio goes in through stdin and comes out of stdout, the run has a hard timeout
//! and an output cap, and the child is killed when the future is dropped (client gone) or on any limit.
use axum::body::Bytes;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

/// Bytes per second of 16 kHz mono 16-bit PCM.
pub const WAV16K_BYTES_PER_S: f64 = 32_000.0;
/// Canonical WAV header size.
const WAV_HEADER: usize = 44;
/// Content-length heuristic for non-WAV input: 128 kbit/s (16 000 B/s), typical of compressed speech/music uploads.
pub const HEURISTIC_BYTES_PER_S: f64 = 16_000.0;

#[derive(Debug)]
pub enum NormErr {
    /// The binary cannot be started (missing or not executable).
    Unavailable(String),
    /// The conversion ran and failed (bad audio, timeout, output above the cap).
    Failed(String),
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

/// `(byte_rate, data_bytes)` of a RIFF/WAVE file; the data size is clamped to what is really there.
fn wav_info(b: &[u8]) -> Option<(u32, usize)> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return None;
    }
    let (mut pos, mut rate) = (12usize, 0u32);
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let size = le32(b, pos + 4)? as usize;
        if id == b"fmt " {
            rate = le32(b, pos + 16)?;
        } else if id == b"data" {
            let avail = b.len() - (pos + 8);
            return Some((rate, size.min(avail)));
        }
        pos = pos.checked_add(8)?.checked_add(size)?.checked_add(size & 1)?;
    }
    None
}

/// Seconds of audio. `normalized` = the bytes are the output of `wav16k_mono` (32 000 B/s by construction).
/// Otherwise a WAV header gives the exact value and anything else uses the 128 kbit/s content-length heuristic.
pub fn estimate_secs(bytes: &[u8], normalized: bool) -> f64 {
    let wav = wav_info(bytes);
    if normalized {
        let data = wav.map(|(_, d)| d).unwrap_or(bytes.len().saturating_sub(WAV_HEADER));
        return data as f64 / WAV16K_BYTES_PER_S;
    }
    match wav {
        Some((rate, data)) if rate > 0 => data as f64 / rate as f64,
        _ => bytes.len() as f64 / HEURISTIC_BYTES_PER_S,
    }
}

/// Content-length-only estimate (streamed uploads: the bytes are not held).
pub fn estimate_secs_from_len(len: u64) -> f64 {
    len as f64 / HEURISTIC_BYTES_PER_S
}

/// ffmpeg writes WAV to a pipe with placeholder sizes; the whole output is in memory, so make the header truthful.
fn fix_wav_sizes(out: &mut [u8]) {
    if out.len() < WAV_HEADER || &out[0..4] != b"RIFF" || &out[8..12] != b"WAVE" {
        return;
    }
    let riff = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&riff.to_le_bytes());
    let mut pos = 12usize;
    while pos + 8 <= out.len() {
        let size = u32::from_le_bytes([out[pos + 4], out[pos + 5], out[pos + 6], out[pos + 7]]) as usize;
        if &out[pos..pos + 4] == b"data" {
            let real = (out.len() - (pos + 8)) as u32;
            out[pos + 4..pos + 8].copy_from_slice(&real.to_le_bytes());
            return;
        }
        match pos.checked_add(8).and_then(|p| p.checked_add(size)).and_then(|p| p.checked_add(size & 1)) {
            Some(n) => pos = n,
            None => return,
        }
    }
}

/// Demuxers the normalizer accepts. The upload is untrusted, so probing is restricted to plain audio/container formats:
/// playlist-like demuxers (hls, concat, ffconcat, sdp ...) can name other files or URLs and are never tried.
const DEMUXERS: &str = "wav,mp3,ogg,flac,mov,mp4,m4a,matroska,webm,aac,opus,amr,amrnb,amrwb,aiff";

/// ffmpeg command line: input only through `pipe:0`, no other protocol, only the whitelisted demuxers.
fn ffmpeg_args() -> Vec<&'static str> {
    vec![
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "pipe",
        "-format_whitelist",
        DEMUXERS,
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
}

/// Convert `input` to WAV 16 kHz mono with `bin`.
pub async fn wav16k_mono(bin: &str, input: Bytes, timeout: Duration, max_out: u64) -> Result<Bytes, NormErr> {
    let mut child = Command::new(bin)
        .args(ffmpeg_args())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| NormErr::Unavailable(format!("cannot run {bin}: {e}")))?;
    let mut stdin = child.stdin.take().expect("piped");
    let mut stdout = child.stdout.take().expect("piped");
    let mut stderr = child.stderr.take().expect("piped");
    // Write and read concurrently: writing everything first deadlocks once the pipes fill up.
    let write = async move {
        let _ = stdin.write_all(&input).await; // BrokenPipe = ffmpeg stopped reading; its exit status tells the story
        drop(stdin);
    };
    let read = async move {
        let mut out = Vec::new();
        let n = (&mut stdout).take(max_out + 1).read_to_end(&mut out).await;
        (n, out)
    };
    let err = async move {
        let mut e = Vec::new();
        let _ = (&mut stderr).take(4096).read_to_end(&mut e).await;
        e
    };
    // Writer and stderr collector run as tasks so the output reader can decide first: once the cap is hit (or the read
    // fails) ffmpeg is killed at once instead of waiting for the other two to finish on their own.
    let mut write_h = tokio::spawn(write);
    let mut err_h = tokio::spawn(err);
    let run = async {
        let (n, mut out) = read.await;
        if n.is_err() || out.len() as u64 > max_out {
            let _ = child.kill().await;
            return Err(NormErr::Failed(format!("normalized audio exceeds the {max_out} byte cap")));
        }
        let _ = (&mut write_h).await;
        let e = (&mut err_h).await.unwrap_or_default();
        let status = child.wait().await.map_err(|e| NormErr::Failed(e.to_string()))?;
        if !status.success() || out.is_empty() {
            let msg = String::from_utf8_lossy(&e).trim().to_string();
            return Err(NormErr::Failed(if msg.is_empty() { format!("{bin} exited with {status}") } else { msg }));
        }
        fix_wav_sizes(&mut out);
        Ok(Bytes::from(out))
    };
    let res = match tokio::time::timeout(timeout, run).await {
        Ok(r) => r,
        Err(_) => Err(NormErr::Failed(format!("{bin} did not finish within {}s", timeout.as_secs_f64()))),
    };
    write_h.abort();
    err_h.abort();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, data: usize, declared: u32) -> Vec<u8> {
        let mut b = b"RIFF".to_vec();
        b.extend((36 + data as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend([1, 0, 1, 0]);
        b.extend((rate / 2).to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend([2, 0, 16, 0]);
        b.extend(b"data");
        b.extend(declared.to_le_bytes());
        b.extend(vec![0u8; data]);
        b
    }

    #[test]
    fn ffmpeg_input_is_restricted_to_pipe_and_audio_demuxers() {
        let a = ffmpeg_args();
        let at = |x: &str| a.iter().position(|v| *v == x).unwrap();
        assert_eq!(a[at("-protocol_whitelist") + 1], "pipe");
        assert!(at("-protocol_whitelist") < at("-i") && at("-format_whitelist") < at("-i"), "input options must precede -i");
        let wl = a[at("-format_whitelist") + 1];
        for ok in ["wav", "mp3", "ogg", "flac", "mov", "matroska", "aac", "amr"] {
            assert!(wl.split(',').any(|d| d == ok), "{ok}");
        }
        for bad in ["hls", "concat", "ffconcat", "sdp", "rtsp", "image2"] {
            assert!(!wl.split(',').any(|d| d == bad), "{bad}");
        }
    }

    /// With a real ffmpeg on PATH: a playlist-like upload that names a local file is rejected, a real WAV still converts.
    #[cfg(unix)]
    #[tokio::test]
    async fn real_ffmpeg_rejects_playlists_when_available() {
        if std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("ffmpeg not installed: skipped");
            return;
        }
        let t = Duration::from_secs(20);
        for evil in [&b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n"[..], b"ffconcat version 1.0\nfile /etc/passwd\n"] {
            let r = wav16k_mono("ffmpeg", Bytes::copy_from_slice(evil), t, 1 << 20).await;
            assert!(matches!(r, Err(NormErr::Failed(_))), "playlist accepted: {r:?}");
        }
        let ok = wav16k_mono("ffmpeg", Bytes::from(wav(16000, 3200, 3200)), t, 1 << 20).await;
        assert!(ok.is_ok(), "{ok:?}");
    }

    #[test]
    fn durations() {
        let w = wav(32_000, 64_000, 64_000);
        assert!((estimate_secs(&w, true) - 2.0).abs() < 1e-9);
        assert!((estimate_secs(&w, false) - 2.0).abs() < 1e-9);
        // placeholder size from a pipe: clamped to the real data
        let w = wav(32_000, 96_000, u32::MAX);
        assert!((estimate_secs(&w, true) - 3.0).abs() < 1e-9);
        // not a WAV: heuristic / 44-byte header assumption
        assert!((estimate_secs(&vec![7u8; 160_000], false) - 10.0).abs() < 1e-9);
        assert!((estimate_secs(&vec![7u8; 320_044], true) - 10.0).abs() < 1e-9);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn output_over_the_cap_kills_ffmpeg_without_waiting_for_it() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("vr-fake-ffmpeg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("ffmpeg");
        // Emits more than the cap, then lingers with stderr open and without reading stdin.
        std::fs::write(&bin, "#!/bin/sh\nhead -c 100000 /dev/zero\nexec sleep 30\n").unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let t0 = std::time::Instant::now();
        let r = wav16k_mono(bin.to_str().unwrap(), Bytes::from_static(b"x"), Duration::from_secs(10), 1000).await;
        let _ = std::fs::remove_dir_all(&dir);
        match r {
            Err(NormErr::Failed(m)) => assert!(m.contains("byte cap"), "{m}"),
            other => panic!("{other:?}"),
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "waited for ffmpeg: {:?}", t0.elapsed());
    }

    #[test]
    fn header_fix() {
        let mut w = wav(32_000, 1000, u32::MAX);
        fix_wav_sizes(&mut w);
        assert_eq!(le32(&w, 40), Some(1000));
        assert_eq!(le32(&w, 4), Some(w.len() as u32 - 8));
    }
}
