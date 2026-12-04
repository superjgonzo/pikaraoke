"""Heuristic singing scores from a dry microphone recording.

YouTube karaoke tracks carry no melody data, so a performance is not compared
to the original vocal line. It is judged on three things a listener would also
notice without one: whether the sung notes belong to the song's key, whether
held notes sit on a pitch rather than between two, and how much of the song
was actually sung. Pure computation apart from reading audio files, so it can
be tested from synthetic signals.
"""

import math
import subprocess
import wave
from dataclasses import dataclass

import numpy as np

# Bump when a formula or constant below changes, so stored scores from an older
# formula can be told apart (and recomputed) rather than ranked against new ones.
SCORER_VERSION = 1

# Pitch tracking. 70-1100 Hz covers a bass's low notes to a soprano's high ones.
_MIN_F0_HZ = 70.0
_MAX_F0_HZ = 1100.0
_HOP_S = 0.010
_WINDOW_S = 0.032
# YIN's aperiodicity threshold: a dip below it is a confident pitch.
_YIN_THRESHOLD = 0.15
# Quieter than this is treated as silence: a wireless receiver's hiss, not a voice.
_SILENCE_DBFS = -45.0
_YIN_BATCH = 2000

# Note segmentation. A held note must last 120 ms; a jump of 0.4 semitones in
# 10 ms, or a drift of 0.8 from where the note started, begins a new one.
_MIN_NOTE_S = 0.12
_NOTE_EDGE_TRIM_FRAMES = 2
_MAX_STEP_SEMITONES = 0.4
_MAX_DRIFT_SEMITONES = 0.8

# Scoring. Each maps a measurement linearly onto 0-100 between two anchors.
# Random singing lands 7 of 12 pitch classes in a scale (58%), so that is zero.
_IN_KEY_ZERO, _IN_KEY_FULL = 0.60, 0.95
# Randomly placed note centres average 25 cents off the grid.
_CENTS_FULL, _CENTS_ZERO = 12.0, 28.0
# Songs have intros, breaks and outros, so under half the song voiced is normal.
_PARTICIPATION_FULL = 0.45
_MIN_VOICED_S = 15.0
_WEIGHTS = {"in_key": 40, "intonation": 35, "participation": 25}

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
# Krumhansl-Kessler key profiles: how strongly each scale degree implies a key.
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_KEY_SAMPLE_RATE = 16000
_KEY_FFT = 4096
_KEY_MIN_HZ, _KEY_MAX_HZ = 60.0, 2000.0


@dataclass(frozen=True)
class Note:
    """A held note: where it starts, how long it lasts, and its pitch in MIDI
    semitones (fractional, so 69.3 is 30 cents sharp of A4)."""

    start_s: float
    duration_s: float
    pitch: float


@dataclass(frozen=True)
class PerformanceScore:
    """A performance's score. total is None when there was too little singing
    to judge; in_key is None when the song's key is unknown."""

    total: int | None
    in_key: int | None
    intonation: int | None
    participation: int
    voiced_seconds: float
    channel: str

    @property
    def grade(self) -> str | None:
        if self.total is None:
            return None
        for floor, grade in ((90, "S"), (80, "A"), (70, "B"), (60, "C")):
            if self.total >= floor:
                return grade
        return "D"


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV as float samples shaped (channels, samples)."""
    with wave.open(path, "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {8 * wav.getsampwidth()}-bit")
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return samples.reshape(-1, channels).T, sample_rate


def track_pitch(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Pitch of a mono signal every 10 ms, in MIDI semitones; NaN where unvoiced.

    YIN (de Cheveigne & Kawahara, 2002), vectorised over frames. Frames below
    the silence floor are skipped before the FFTs, which is most of a song.
    """
    hop = round(_HOP_S * sample_rate)
    window = round(_WINDOW_S * sample_rate)
    tau_min = max(1, math.floor(sample_rate / _MAX_F0_HZ))
    tau_max = math.ceil(sample_rate / _MIN_F0_HZ)
    frame_len = window + tau_max + 1
    if samples.size < frame_len:
        return np.full(0, np.nan)

    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_len)[::hop]
    rms = np.sqrt(np.mean(frames[:, :window] ** 2, axis=1))
    loud = 20 * np.log10(np.maximum(rms, 1e-10)) > _SILENCE_DBFS

    pitch = np.full(len(frames), np.nan)
    loud_idx = np.flatnonzero(loud)
    for start in range(0, len(loud_idx), _YIN_BATCH):
        idx = loud_idx[start : start + _YIN_BATCH]
        pitch[idx] = _yin_batch(
            frames[idx].astype(np.float64), window, tau_min, tau_max, sample_rate
        )
    return _smooth(pitch)


def _yin_batch(
    frames: np.ndarray, window: int, tau_min: int, tau_max: int, sample_rate: int
) -> np.ndarray:
    """YIN f0 for a batch of frames, as MIDI semitones; NaN where aperiodic."""
    n_fft = 1 << (frames.shape[1] + window).bit_length()
    head = np.fft.rfft(frames[:, :window], n_fft)
    full = np.fft.rfft(frames, n_fft)
    corr = np.fft.irfft(np.conj(head) * full, n_fft)[:, : tau_max + 1]

    # Difference function d(tau) = E[0:W] + E[tau:tau+W] - 2 * corr(tau).
    energy = np.concatenate([np.zeros((len(frames), 1)), np.cumsum(frames**2, axis=1)], axis=1)
    e_head = energy[:, window] - energy[:, 0]
    e_lag = energy[:, window : window + tau_max + 1] - energy[:, : tau_max + 1]
    diff = np.maximum(e_head[:, None] + e_lag - 2 * corr, 0.0)

    # Cumulative mean normalised difference, which keeps tau=0 from winning.
    cmnd = np.ones_like(diff)
    running = np.cumsum(diff[:, 1:], axis=1)
    cmnd[:, 1:] = diff[:, 1:] * np.arange(1, tau_max + 1) / np.maximum(running, 1e-12)

    # First dip under the threshold, then down to the bottom of that dip.
    region = cmnd[:, tau_min:tau_max]
    below = region < _YIN_THRESHOLD
    found = below.any(axis=1)
    lag = np.argmax(below, axis=1)
    rows = np.arange(len(frames))
    last = region.shape[1] - 1
    while True:
        nxt = np.minimum(lag + 1, last)
        step = found & (lag < last) & (region[rows, nxt] < region[rows, lag])
        if not step.any():
            break
        lag = np.where(step, nxt, lag)

    # Parabolic interpolation for sub-sample lag.
    tau = lag + tau_min
    y0, y1, y2 = cmnd[rows, tau - 1], cmnd[rows, tau], cmnd[rows, tau + 1]
    denom = y0 - 2 * y1 + y2
    shift = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / np.where(denom == 0, 1, denom), 0)
    f0 = sample_rate / (tau + np.clip(shift, -1, 1))
    return np.where(found, 69 + 12 * np.log2(f0 / 440.0), np.nan)


def _smooth(pitch: np.ndarray) -> np.ndarray:
    """5-frame median over voiced frames, dropping voiced blips under 30 ms."""
    padded = np.pad(pitch, 2, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
    voiced = ~np.isnan(pitch)
    smoothed = np.full_like(pitch, np.nan)
    smoothed[voiced] = np.nanmedian(windows[voiced], axis=1)
    support = np.sum(~np.isnan(windows), axis=1)
    smoothed[support < 3] = np.nan
    return smoothed


def find_notes(pitch: np.ndarray) -> list[Note]:
    """Split a pitch track into held notes, ignoring slides between them."""
    min_frames = round(_MIN_NOTE_S / _HOP_S)
    notes: list[Note] = []

    def close(start: int, end: int) -> None:
        if end - start < min_frames:
            return
        trim = _NOTE_EDGE_TRIM_FRAMES
        centre = float(np.median(pitch[start + trim : end - trim]))
        notes.append(Note(start * _HOP_S, (end - start) * _HOP_S, centre))

    start: int | None = None
    anchor = 0.0
    for i, value in enumerate(pitch):
        if np.isnan(value):
            if start is not None:
                close(start, i)
                start = None
            continue
        if start is not None and (
            abs(value - pitch[i - 1]) > _MAX_STEP_SEMITONES
            or abs(value - anchor) > _MAX_DRIFT_SEMITONES
        ):
            close(start, i)
            start = None
        if start is None:
            start, anchor = i, float(value)
        else:
            anchor += (value - anchor) / (i - start + 1)
    if start is not None:
        close(start, len(pitch))
    return notes


def parse_key(key: str) -> tuple[int, bool]:
    """'F#m' -> (6, True): the tonic's pitch class (C = 0) and whether minor."""
    minor = key.endswith("m")
    name = key[:-1] if minor else key
    name = _FLATS.get(name, name)
    if name not in _NOTE_NAMES:
        raise ValueError(f"Unrecognised key: {key!r}")
    return _NOTE_NAMES.index(name), minor


def _linear(value: float, zero: float, full: float) -> int:
    """Map value onto 0-100, 0 at `zero` and 100 at `full` (either direction)."""
    return round(100 * min(1.0, max(0.0, (value - zero) / (full - zero))))


def _tuning_offset(notes: list[Note]) -> float:
    """The singer's average offset from the A440 grid, in semitones (-0.5, 0.5].

    Measured as a circular mean, so a singer matching a track tuned to A432 is
    judged against that tuning rather than marked 30 cents flat on every note.
    """
    weights = np.array([n.duration_s for n in notes])
    phase = np.exp(2j * np.pi * np.array([n.pitch for n in notes]))
    return float(np.angle(np.sum(weights * phase)) / (2 * np.pi))


def score_pitch_track(
    pitch: np.ndarray, duration_s: float, key: str | None, semitones: int, channel: str
) -> PerformanceScore:
    """Score one channel's pitch track against the song's key.

    Args:
        pitch: track_pitch() output for the singer's channel.
        duration_s: Length of the recording, for participation.
        key: The song's key as stored in songs.musical_key ("A", "F#m"), or None.
        semitones: The transpose the song played in, which moves the key with it.
        channel: Which mic channel this was, recorded with the score.
    """
    voiced_s = float(np.count_nonzero(~np.isnan(pitch)) * _HOP_S)
    participation = _linear(voiced_s / max(duration_s, 1e-9), 0.0, _PARTICIPATION_FULL)
    notes = find_notes(pitch)
    if voiced_s < _MIN_VOICED_S or not notes:
        return PerformanceScore(None, None, None, participation, voiced_s, channel)

    offset = _tuning_offset(notes)
    centred = np.array([n.pitch for n in notes]) - offset
    durations = np.array([n.duration_s for n in notes])
    cents_off = np.abs(centred - np.round(centred)) * 100
    intonation = _linear(float(np.average(cents_off, weights=durations)), _CENTS_ZERO, _CENTS_FULL)

    parts = {"intonation": intonation, "participation": participation}
    in_key = None
    if key:
        tonic, minor = parse_key(key)
        scale = {(tonic + semitones + d) % 12 for d in (_MINOR_SCALE if minor else _MAJOR_SCALE)}
        in_scale = np.array([int(round(p)) % 12 in scale for p in centred])
        in_key = _linear(float(np.average(in_scale, weights=durations)), _IN_KEY_ZERO, _IN_KEY_FULL)
        parts["in_key"] = in_key

    weight = sum(_WEIGHTS[name] for name in parts)
    total = round(sum(_WEIGHTS[name] * value for name, value in parts.items()) / weight)
    return PerformanceScore(total, in_key, intonation, participation, voiced_s, channel)


def score_recording(path: str, key: str | None, semitones: int = 0) -> PerformanceScore:
    """Score a mic recording, judging whichever channel had the most singing.

    With one mic per channel, the busier channel is the one the queued singer
    used; the other is a mic left on in someone's hand.
    """
    samples, sample_rate = read_wav(path)
    duration_s = samples.shape[1] / sample_rate
    names = ["left", "right"] if len(samples) == 2 else [f"ch{i + 1}" for i in range(len(samples))]
    tracks = [track_pitch(channel, sample_rate) for channel in samples]
    busiest = int(np.argmax([np.count_nonzero(~np.isnan(t)) for t in tracks]))
    return score_pitch_track(tracks[busiest], duration_s, key, semitones, names[busiest])


def detect_key(samples: np.ndarray, sample_rate: int) -> str:
    """Estimate a song's key from its audio: 'A' for A major, 'F#m' for F# minor.

    Folds the spectrum into a 12-bin chroma profile and picks the key whose
    Krumhansl-Kessler profile correlates best with it.
    """
    hop = _KEY_FFT // 2
    if samples.size < _KEY_FFT:
        raise ValueError("Too little audio to detect a key")
    frames = np.lib.stride_tricks.sliding_window_view(samples, _KEY_FFT)[::hop]
    freqs = np.fft.rfftfreq(_KEY_FFT, 1 / sample_rate)
    band = (freqs >= _KEY_MIN_HZ) & (freqs <= _KEY_MAX_HZ)
    pitch_class = np.round(12 * np.log2(freqs[band] / 440.0) + 69).astype(int) % 12
    taper = np.hanning(_KEY_FFT)

    magnitude = np.zeros(band.sum())
    for start in range(0, len(frames), 512):
        spectrum = np.abs(np.fft.rfft(frames[start : start + 512] * taper, axis=1))
        magnitude += spectrum[:, band].sum(axis=0)
    chroma = np.bincount(pitch_class, weights=magnitude, minlength=12)

    best_key, best_r = "C", -2.0
    for tonic in range(12):
        for profile, suffix in ((_MAJOR_PROFILE, ""), (_MINOR_PROFILE, "m")):
            r = float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1])
            if r > best_r:
                best_key, best_r = _NOTE_NAMES[tonic] + suffix, r
    return best_key


def decode_mono(
    path: str, sample_rate: int = _KEY_SAMPLE_RATE, data: bytes | None = None
) -> np.ndarray:
    """Decode any media file's audio to mono float samples with ffmpeg.

    Args:
        path: The file, or "pipe:0" to decode `data` instead.
        data: Encoded audio to feed ffmpeg on stdin, for audio not on disk.
    """
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ],
        input=data,
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4")


def detect_key_of_file(path: str) -> str:
    """Estimate the key of a song file's backing track."""
    return detect_key(decode_mono(path), _KEY_SAMPLE_RATE)
