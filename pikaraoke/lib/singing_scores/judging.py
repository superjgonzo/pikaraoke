"""Turning a recorded performance into a score out of 100.

There is no melody to compare against (YouTube karaoke tracks don't come with
one), so a performance is judged on three things a listener would notice:

  in key         Are the sung notes ones that belong to the song's key?
  intonation     Are held notes sung right on a note, not between two?
  participation  How much of the song was actually sung?

Each becomes a score out of 100, and the total is a weighted average.
"""

from dataclasses import dataclass

import numpy as np

from pikaraoke.lib.singing_scores.audio import read_wav
from pikaraoke.lib.singing_scores.keys import notes_in_key, pitch_class
from pikaraoke.lib.singing_scores.pitch import (
    FRAME_STEP_SECONDS,
    Note,
    find_notes,
    loudness_per_frame,
    track_pitch,
)

# Bump whenever a rule or number below changes, so stored scores record which
# version of the rules produced them.
#   1: the first rules.
#   2: duets scored per mic, and the other singer's leak ignored.
SCORER_VERSION = 2

# How much each part counts towards the total.
WEIGHTS = {"in_key": 40, "intonation": 35, "participation": 25}

# Each part is scored on a straight line between a "worth 0" point and a
# "worth 100" point; anything past either end is clamped to 0 or 100.
#
# In key: the share of singing time on notes in the key. Singing random notes
# would still land on a key's notes 7 times in 12 (58%), so that is worth 0.
_IN_KEY_WORTH_0 = 0.60
_IN_KEY_WORTH_100 = 0.95
# Intonation: how far, on average, held notes sit from the nearest true note,
# in cents (hundredths of a semitone). Random pitches average 25 cents off.
_CENTS_OFF_WORTH_0 = 28.0
_CENTS_OFF_WORTH_100 = 12.0
# Participation: the share of the song with singing in it. Songs have intros,
# instrumental breaks and outros, so 45% is already singing all of it.
_SHARE_SUNG_WORTH_0 = 0.0
_SHARE_SUNG_WORTH_100 = 0.45

# For the score screen: a held note counts as "spot on" when it is within this
# many cents of a true note, a quarter of the way to the next one. That is
# roughly where most listeners start to hear a note as off. (The score itself
# uses the average distance, above; this is only to show people.)
_SPOT_ON_WITHIN_CENTS = 25.0

# Less singing than this is not enough to judge fairly, so there is no score.
_MIN_SECONDS_SUNG = 15.0

# Each mic also picks up, much more quietly, whoever is singing into the other
# one. A mic's sound only counts as its own singer while it is no more than
# this much quieter than the other mic. A singer's own mic, held at the mouth,
# is usually 25-30 dB louder than the leak, so this leaves room for the two
# mics' gain knobs being set differently.
_LEAK_FROM_OTHER_MIC_DB = 18.0


@dataclass(frozen=True)
class PerformanceScore:
    """One performance's scores, each out of 100.

    total and intonation are None when there was too little singing to judge;
    in_key is None when the song's key is not known yet.

    The last few fields are the measurements behind the scores, so the score
    screen can show what was actually heard, not just the numbers out of 100.
    """

    total: int | None
    in_key: int | None
    intonation: int | None
    participation: int
    voiced_seconds: float
    channel: str
    # How long the recording was: the song, from start to end.
    recording_seconds: float = 0.0
    # How many held notes were found in the singing.
    notes_held: int = 0
    # How many of those were spot on (see _SPOT_ON_WITHIN_CENTS).
    notes_spot_on: int = 0
    # The share of singing time (0 to 1) on notes in the song's key.
    share_in_key: float | None = None

    @property
    def grade(self) -> str | None:
        if self.total is None:
            return None
        for lowest_score, grade in ((90, "S"), (80, "A"), (70, "B"), (60, "C")):
            if self.total >= lowest_score:
                return grade
        return "D"


@dataclass(frozen=True)
class RecordingScores:
    """The scores from one song's recording.

    singer: the score for the person who queued the song.
    second_mic: in a duet, mic 2's score. Saved for the duet partner when one
        was named; otherwise only shown, as nobody is known to have held mic 2.
    """

    singer: PerformanceScore
    second_mic: PerformanceScore | None = None


def score_recording(
    path: str, song_key: str | None, transpose: int = 0, is_duet: bool = False
) -> RecordingScores:
    """Score a microphone recording, one mic per channel.

    In a duet each mic gets its own score: mic 1 (the left channel) for the
    person who queued the song, mic 2 for their partner. Otherwise the mic with
    the most singing is the singer's, and any other is a mic left switched on
    in someone's hand.

    Args:
        path: The WAV recording.
        song_key: The song's key ("A", "F#m"), or None if not known yet.
        transpose: Semitones the song was shifted by when it played.
        is_duet: A partner was named for mic 2, so score both mics even if one
            of them sang very little. Without one, it is still treated as a
            duet when both mics had enough singing to judge.
    """
    channels, sample_rate = read_wav(path)
    recording_seconds = channels.shape[1] / sample_rate

    # Step 1: the pitch sung into each mic, without the other singer's leak.
    pitch_per_channel = _pitch_of_each_singer(channels, sample_rate)

    def judge(index: int) -> PerformanceScore:
        return judge_pitch_track(
            pitch_per_channel[index],
            recording_seconds,
            song_key,
            transpose,
            mic_channel=_channel_name(index, len(channels)),
        )

    # Step 2: a duet if a partner was named, or if both mics had enough
    # singing to judge.
    seconds_sung_per_channel = [seconds_of_singing(pitch) for pitch in pitch_per_channel]
    mics_with_singing = [s for s in seconds_sung_per_channel if s >= _MIN_SECONDS_SUNG]
    if len(channels) == 2 and (is_duet or len(mics_with_singing) == 2):
        return RecordingScores(singer=judge(0), second_mic=judge(1))

    # Step 3: otherwise a solo, on whichever mic had the most singing.
    busiest = int(np.argmax(seconds_sung_per_channel))
    return RecordingScores(singer=judge(busiest))


def _pitch_of_each_singer(channels: np.ndarray, sample_rate: int) -> list[np.ndarray]:
    """Each channel's pitch track, keeping only what its own singer sang.

    With two mics, a moment on one mic only counts when that mic isn't far
    quieter than the other. If it is, that sound is the other singer leaking in.
    """
    pitch_per_channel = [track_pitch(channel, sample_rate) for channel in channels]
    if len(channels) != 2:
        return pitch_per_channel

    loudness = [loudness_per_frame(channel, sample_rate) for channel in channels]
    for this_mic, other_mic in ((0, 1), (1, 0)):
        pitch = pitch_per_channel[this_mic].copy()
        frames = min(len(pitch), len(loudness[this_mic]), len(loudness[other_mic]))
        far_quieter = loudness[this_mic][:frames] < (
            loudness[other_mic][:frames] - _LEAK_FROM_OTHER_MIC_DB
        )
        pitch[:frames][far_quieter] = np.nan
        pitch_per_channel[this_mic] = pitch
    return pitch_per_channel


def judge_pitch_track(
    pitch: np.ndarray,
    recording_seconds: float,
    song_key: str | None,
    transpose: int,
    mic_channel: str,
) -> PerformanceScore:
    """Score one channel's pitch track (from track_pitch)."""
    seconds_sung = seconds_of_singing(pitch)
    participation = participation_score(seconds_sung, recording_seconds)
    notes = find_notes(pitch)

    if seconds_sung < _MIN_SECONDS_SUNG or not notes:
        return PerformanceScore(
            total=None,
            in_key=None,
            intonation=None,
            participation=participation,
            voiced_seconds=seconds_sung,
            channel=mic_channel,
            recording_seconds=recording_seconds,
            notes_held=len(notes),
        )

    intonation = _scale_to_100(average_cents_off(notes), _CENTS_OFF_WORTH_0, _CENTS_OFF_WORTH_100)

    share_in_key = None
    in_key = None
    if song_key:
        share_in_key = share_of_singing_in_key(notes, song_key, transpose)
        in_key = _scale_to_100(share_in_key, _IN_KEY_WORTH_0, _IN_KEY_WORTH_100)

    return PerformanceScore(
        total=_weighted_total(in_key=in_key, intonation=intonation, participation=participation),
        in_key=in_key,
        intonation=intonation,
        participation=participation,
        voiced_seconds=seconds_sung,
        channel=mic_channel,
        recording_seconds=recording_seconds,
        notes_held=len(notes),
        notes_spot_on=count_notes_spot_on(notes),
        share_in_key=share_in_key,
    )


def seconds_of_singing(pitch: np.ndarray) -> float:
    """How many seconds of a pitch track have someone singing."""
    sung_frames = np.count_nonzero(~np.isnan(pitch))
    return float(sung_frames * FRAME_STEP_SECONDS)


def participation_score(seconds_sung: float, recording_seconds: float) -> int:
    share_sung = seconds_sung / max(recording_seconds, 1e-9)
    return _scale_to_100(share_sung, _SHARE_SUNG_WORTH_0, _SHARE_SUNG_WORTH_100)


def average_cents_off(notes: list[Note]) -> float:
    """How far held notes sit from the nearest true note, on average, in cents
    (hundredths of a semitone). Longer notes count for more."""
    return float(np.average(_cents_off_each_note(notes), weights=_durations(notes)))


def count_notes_spot_on(notes: list[Note]) -> int:
    """How many held notes were close enough to a true note to sound right."""
    return int(np.count_nonzero(_cents_off_each_note(notes) <= _SPOT_ON_WITHIN_CENTS))


def _cents_off_each_note(notes: list[Note]) -> np.ndarray:
    """How far each held note sits from the nearest true note, in cents."""
    pitches = _in_singers_own_tuning(notes)
    return np.abs(pitches - np.round(pitches)) * 100


def share_of_singing_in_key(notes: list[Note], song_key: str, transpose: int) -> float:
    """The share of singing time (0 to 1) spent on notes in the song's key."""
    key_notes = notes_in_key(song_key, transpose)
    pitches = _in_singers_own_tuning(notes)
    in_key = np.array([pitch_class(pitch) in key_notes for pitch in pitches])
    return float(np.average(in_key, weights=_durations(notes)))


def _in_singers_own_tuning(notes: list[Note]) -> np.ndarray:
    """The notes' pitches, shifted to cancel out the singer's overall tuning.

    Some backing tracks are tuned a little off standard pitch (to A = 432 Hz
    instead of 440, say). A singer matching that track would be about 30 cents
    flat on every note, and lose marks for singing it right. So instead, each
    note is judged against the singer's own average tuning.

    The average has to go "round a circle": a note 0.4 sharp and a note 0.4
    flat of the next note up are only 0.2 apart, not 0.8. Each note's offset
    becomes an angle, the angles are averaged, and the average angle is turned
    back into an offset.
    """
    pitches = np.array([note.pitch for note in notes])
    angles = 2 * np.pi * pitches  # one full turn per semitone
    average_direction = np.sum(_durations(notes) * np.exp(1j * angles))
    tuning_offset = np.angle(average_direction) / (2 * np.pi)
    return pitches - tuning_offset


def _durations(notes: list[Note]) -> np.ndarray:
    return np.array([note.duration_s for note in notes])


def _weighted_total(**parts: int | None) -> int:
    """The weighted average of the parts that could be scored (a part is None
    when it couldn't, like in_key for a song whose key is unknown)."""
    scored = {name: score for name, score in parts.items() if score is not None}
    total_weight = sum(WEIGHTS[name] for name in scored)
    weighted_sum = sum(WEIGHTS[name] * score for name, score in scored.items())
    return round(weighted_sum / total_weight)


def _scale_to_100(value: float, worth_0: float, worth_100: float) -> int:
    """Place value on a straight line from worth_0 (scores 0) to worth_100
    (scores 100), clamped to 0..100. Works in either direction, for measures
    where lower is better."""
    fraction = (value - worth_0) / (worth_100 - worth_0)
    return round(100 * min(1.0, max(0.0, fraction)))


def _channel_name(index: int, channel_count: int) -> str:
    if channel_count == 2:
        return ("left", "right")[index]
    return f"ch{index + 1}"
