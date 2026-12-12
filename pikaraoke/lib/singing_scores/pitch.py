"""Finding the pitch someone is singing, and the notes they hold.

Pitches here are MIDI note numbers: 60 is middle C, 69 is the A above it
(440 Hz), and each semitone adds 1. Fractions sit between notes, so 69.3 is
an A sung 30 cents (0.3 of a semitone) sharp.

How the pitch is found (the "YIN" method, de Cheveigne & Kawahara, 2002):
a sung note is a waveform that repeats. Slide a copy of a short stretch of
the recording along itself; the shortest slide at which the copy lines up
with the original again is the length of one repeat (the period), and the
pitch is 1 / period. Breaths, hiss and silence never line up, so they get no
pitch at all.
"""

import math
from dataclasses import dataclass

import numpy as np

# One pitch reading every 10 ms.
FRAME_STEP_SECONDS = 0.010
# Each reading compares 32 ms of audio: long enough for a few repeats of a low note.
_WINDOW_SECONDS = 0.032
# The range of a human singing voice, from a low bass note to a high soprano one.
_LOWEST_VOICE_HZ = 70.0
_HIGHEST_VOICE_HZ = 1100.0
# How well the slid copy must line up to count as a pitch: 0 is a perfect match,
# 1 is no better than chance. Lower is stricter.
_MATCH_THRESHOLD = 0.15
# Quieter than this (in decibels below full scale) is silence or receiver hiss,
# so it is skipped without looking for a pitch. This skips most of a song.
_SILENCE_DB = -45.0
# Frames analysed together, to keep memory use small on a Raspberry Pi.
_FRAMES_PER_BATCH = 2000

# A held note must last at least 120 ms.
_SHORTEST_NOTE_FRAMES = 12
# The first and last 20 ms of a note are the voice settling, not the note.
_NOTE_EDGE_FRAMES = 2
# A note has ended when the pitch jumps this far (in semitones) in one 10 ms step...
_NOTE_JUMP_SEMITONES = 0.4
# ...or drifts this far from the note's average so far.
_NOTE_DRIFT_SEMITONES = 0.8


@dataclass(frozen=True)
class Note:
    """One held note: when it starts, how long it lasts, and its pitch (MIDI)."""

    start_s: float
    duration_s: float
    pitch: float


def hz_to_midi(frequency_hz: np.ndarray | float) -> np.ndarray | float:
    """Convert a frequency to a MIDI note number (440 Hz -> 69)."""
    return 69 + 12 * np.log2(frequency_hz / 440.0)


# ---------------------------------------------------------------------------
# The pitch track: one reading every 10 ms
# ---------------------------------------------------------------------------


def track_pitch(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """The pitch sung every 10 ms, as MIDI numbers; NaN where nobody is singing.

    Args:
        samples: One channel of audio, -1.0..1.0.
        sample_rate: Samples per second.
    """
    step = round(FRAME_STEP_SECONDS * sample_rate)
    window = round(_WINDOW_SECONDS * sample_rate)
    # A pitch's period, measured in samples: high notes repeat quickly, low notes slowly.
    shortest_period = max(1, math.floor(sample_rate / _HIGHEST_VOICE_HZ))
    longest_period = math.ceil(sample_rate / _LOWEST_VOICE_HZ)
    # Each frame holds the window plus room to slide it by up to a whole period.
    frame_length = window + longest_period + 1
    if samples.size < frame_length:
        return np.full(0, np.nan)

    # Overlapping frames, one starting every 10 ms (a view, so nothing is copied).
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_length)[::step]
    pitch = np.full(len(frames), np.nan)

    loud_frames = np.flatnonzero(_loudness_db(frames[:, :window]) > _SILENCE_DB)
    for start in range(0, len(loud_frames), _FRAMES_PER_BATCH):
        batch = loud_frames[start : start + _FRAMES_PER_BATCH]
        pitch[batch] = _pitch_of_frames(
            frames[batch].astype(np.float64), window, shortest_period, longest_period, sample_rate
        )
    return _remove_glitches(pitch)


def loudness_per_frame(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """How loud each frame is, in decibels, lined up with track_pitch's frames
    (one every 10 ms), so the two can be compared frame by frame."""
    step = round(FRAME_STEP_SECONDS * sample_rate)
    window = round(_WINDOW_SECONDS * sample_rate)
    longest_period = math.ceil(sample_rate / _LOWEST_VOICE_HZ)
    frame_length = window + longest_period + 1
    if samples.size < frame_length:
        return np.full(0, -np.inf)
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_length)[::step]
    return _loudness_db(frames[:, :window])


def _loudness_db(windows: np.ndarray) -> np.ndarray:
    """The loudness of each frame, in decibels (0 is the loudest possible).

    Works through the frames a batch at a time. The frames overlap, so all of
    them at once would be a copy of the song many times over: hundreds of MB
    for a five-minute song, which a Raspberry Pi needs for the video.
    """
    loudness_db = np.empty(len(windows))
    for start in range(0, len(windows), _FRAMES_PER_BATCH):
        batch = windows[start : start + _FRAMES_PER_BATCH].astype(np.float64)
        loudness = np.sqrt(np.mean(batch**2, axis=1))
        loudness_db[start : start + _FRAMES_PER_BATCH] = 20 * np.log10(np.maximum(loudness, 1e-10))
    return loudness_db


def _pitch_of_frames(
    frames: np.ndarray, window: int, shortest_period: int, longest_period: int, sample_rate: int
) -> np.ndarray:
    """The pitch in each frame (MIDI), or NaN where no pitch is clear.

    Works on a whole batch of frames at once, one row per frame, for speed.
    """
    mismatch = _mismatch_at_each_slide(frames, window, longest_period)
    mismatch = _compared_to_average(mismatch)
    period, has_pitch = _find_period(mismatch, shortest_period, longest_period)
    exact_period = _refine_between_samples(mismatch, period)
    return np.where(has_pitch, hz_to_midi(sample_rate / exact_period), np.nan)


def _mismatch_at_each_slide(frames: np.ndarray, window: int, longest_period: int) -> np.ndarray:
    """How badly the window lines up with a copy of itself slid by 0, 1, 2, ...
    samples: the sum of squared differences between the two.

    Returns one row per frame and one column per slide. Small means a good match.

    Computing every slide directly would be slow on a Pi, so this uses the
    identity  sum((a - b)^2) = sum(a^2) + sum(b^2) - 2 * sum(a * b),  where the
    last term for every slide at once (the correlation) comes from one FFT.
    """
    slides = longest_period + 1

    # The correlation term: sum(a * b) for every slide.
    fft_size = 1 << (frames.shape[1] + window).bit_length()  # big enough not to wrap around
    window_spectrum = np.fft.rfft(frames[:, :window], fft_size)
    frame_spectrum = np.fft.rfft(frames, fft_size)
    correlation = np.fft.irfft(np.conj(window_spectrum) * frame_spectrum, fft_size)[:, :slides]

    # The energy terms: sum(a^2) and sum(b^2). A running total of squared
    # samples gives the energy of any stretch as one subtraction.
    running_energy = np.cumsum(frames**2, axis=1)
    running_energy = np.concatenate([np.zeros((len(frames), 1)), running_energy], axis=1)
    window_energy = running_energy[:, window] - running_energy[:, 0]
    slid_window_energy = running_energy[:, window : window + slides] - running_energy[:, :slides]

    mismatch = window_energy[:, np.newaxis] + slid_window_energy - 2 * correlation
    return np.maximum(mismatch, 0.0)  # rounding can leave tiny negative values


def _compared_to_average(mismatch: np.ndarray) -> np.ndarray:
    """Divide each slide's mismatch by the average mismatch of all smaller slides.

    A slide of zero always matches perfectly, which would otherwise win every
    time. After this, about 1.0 means "no better than average" and values near
    0 stand out as real repeats, whatever the volume.
    """
    compared = np.ones_like(mismatch)
    slide_numbers = np.arange(1, mismatch.shape[1])
    average_so_far = np.cumsum(mismatch[:, 1:], axis=1) / slide_numbers
    compared[:, 1:] = mismatch[:, 1:] / np.maximum(average_so_far, 1e-12)
    return compared


def _find_period(
    mismatch: np.ndarray, shortest_period: int, longest_period: int
) -> tuple[np.ndarray, np.ndarray]:
    """For each frame, the first slide that matches well enough, moved down to
    the very bottom of that dip.

    Taking the *first* good match, not the best one, avoids reporting a note an
    octave low: twice the period also lines up, sometimes slightly better.

    Returns:
        (period in whole samples, whether a pitch was found) for each frame.
    """
    candidates = mismatch[:, shortest_period:longest_period]
    good_enough = candidates < _MATCH_THRESHOLD
    has_pitch = good_enough.any(axis=1)
    first_good = np.argmax(good_enough, axis=1)  # index of the first True in each row
    bottom = _slide_to_bottom_of_dip(candidates, first_good, has_pitch)
    return bottom + shortest_period, has_pitch


def _slide_to_bottom_of_dip(
    candidates: np.ndarray, position: np.ndarray, has_pitch: np.ndarray
) -> np.ndarray:
    """Step each frame's position along while the next slide matches better.

    Moves every frame one step per pass, and stops once no frame can move.
    """
    rows = np.arange(len(candidates))
    last = candidates.shape[1] - 1
    while True:
        next_position = np.minimum(position + 1, last)
        better_next = candidates[rows, next_position] < candidates[rows, position]
        can_move = has_pitch & (position < last) & better_next
        if not can_move.any():
            return position
        position = np.where(can_move, next_position, position)


def _refine_between_samples(mismatch: np.ndarray, period: np.ndarray) -> np.ndarray:
    """The real period usually falls between two whole samples. Fit a curve
    (a parabola) through the dip's bottom and its two neighbours, and use
    the curve's lowest point."""
    rows = np.arange(len(mismatch))
    before = mismatch[rows, period - 1]
    bottom = mismatch[rows, period]
    after = mismatch[rows, period + 1]
    curvature = before - 2 * bottom + after
    flat = np.abs(curvature) <= 1e-12
    offset = np.where(flat, 0.0, 0.5 * (before - after) / np.where(flat, 1.0, curvature))
    return period + np.clip(offset, -1, 1)


def _remove_glitches(pitch: np.ndarray) -> np.ndarray:
    """Clean up the pitch track.

    Each sung frame takes the median of itself and its two neighbours on each
    side, which removes one-frame mistakes such as a sudden octave jump. Sung
    frames with fewer than 3 sung frames in that group of 5 are blips too short
    to be singing, and are dropped.
    """
    padded = np.pad(pitch, 2, constant_values=np.nan)
    groups_of_five = np.lib.stride_tricks.sliding_window_view(padded, 5)
    sung = ~np.isnan(pitch)

    cleaned = np.full_like(pitch, np.nan)
    cleaned[sung] = np.nanmedian(groups_of_five[sung], axis=1)
    sung_in_group = np.sum(~np.isnan(groups_of_five), axis=1)
    cleaned[sung_in_group < 3] = np.nan
    return cleaned


# ---------------------------------------------------------------------------
# Notes: the steady stretches of the pitch track
# ---------------------------------------------------------------------------


def find_notes(pitch: np.ndarray) -> list[Note]:
    """Split a pitch track into held notes, leaving out the slides between them.

    A note carries on while each reading stays close to the one before (no
    sudden jump) and close to the note's average so far (no slow drift into the
    next note). It ends at a jump, a drift, or a gap in the singing.
    """
    notes: list[Note] = []
    note_start: int | None = None
    note_average = 0.0

    for frame, value in enumerate(pitch):
        singing = not np.isnan(value)

        if note_start is not None:
            if not singing or _leaves_the_note(value, pitch[frame - 1], note_average):
                _keep_if_held(notes, pitch, note_start, frame)
                note_start = None

        if not singing:
            continue
        if note_start is None:
            note_start, note_average = frame, float(value)
        else:
            frames_in_note = frame - note_start + 1
            note_average += (value - note_average) / frames_in_note

    if note_start is not None:
        _keep_if_held(notes, pitch, note_start, len(pitch))
    return notes


def _leaves_the_note(value: float, previous: float, note_average: float) -> bool:
    jumped = abs(value - previous) > _NOTE_JUMP_SEMITONES
    drifted = abs(value - note_average) > _NOTE_DRIFT_SEMITONES
    return jumped or drifted


def _keep_if_held(notes: list[Note], pitch: np.ndarray, start: int, end: int) -> None:
    """Add frames start..end as a note, if they lasted long enough to be one."""
    if end - start < _SHORTEST_NOTE_FRAMES:
        return
    settled = pitch[start + _NOTE_EDGE_FRAMES : end - _NOTE_EDGE_FRAMES]
    notes.append(
        Note(
            start_s=start * FRAME_STEP_SECONDS,
            duration_s=(end - start) * FRAME_STEP_SECONDS,
            pitch=float(np.median(settled)),
        )
    )
