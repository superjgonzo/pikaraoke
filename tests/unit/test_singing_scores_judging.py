"""Tests for heuristic singing scores, driven by synthetic signals."""

import wave

import numpy as np
import pytest

from pikaraoke.lib.singing_scores.judging import judge_pitch_track, score_recording
from pikaraoke.lib.singing_scores.keys import detect_key, parse_key
from pikaraoke.lib.singing_scores.pitch import find_notes, track_pitch

SR = 16000
C_MAJOR_RUN = [60, 62, 64, 65, 67, 69, 71, 72]


def tone(midi_note: float, seconds: float, cents_sharp: float = 0.0) -> np.ndarray:
    """A voice-like sung note: the note's frequency plus quieter overtones
    (at 2x, 3x, 4x and 5x the frequency), as a real voice has."""
    times = np.arange(int(seconds * SR)) / SR
    frequency = 440 * 2 ** ((midi_note - 69 + cents_sharp / 100) / 12)
    overtones = [
        0.2 / multiple * np.sin(2 * np.pi * multiple * frequency * times)
        for multiple in range(1, 6)
    ]
    return sum(overtones).astype(np.float32)


def melody(notes: list[int], count: int, cents_sharp: list[float] | None = None) -> np.ndarray:
    """`count` half-second notes, cycling through `notes`. cents_sharp, if
    given, detunes each note in turn."""
    sung = []
    for i in range(count):
        note = notes[i % len(notes)]
        detune = cents_sharp[i] if cents_sharp else 0.0
        sung.append(tone(note, 0.5, detune))
    return np.concatenate(sung)


def score(audio: np.ndarray, key: str | None = "C", transpose: int = 0, seconds=None):
    """Score some synthetic singing, as if sung into the left mic."""
    pitch = track_pitch(audio, SR)
    recording_seconds = seconds or len(audio) / SR
    return judge_pitch_track(pitch, recording_seconds, key, transpose, "left")


def write_wav(path, left: np.ndarray, right: np.ndarray) -> str:
    pcm = (np.stack([left, right], axis=1) * 32767).astype("<i2")
    with wave.Wave_write(str(path)) as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())
    return str(path)


class TestTrackPitch:
    @pytest.mark.parametrize("midi", [45, 57, 69, 81])
    def test_finds_pitch_across_vocal_range(self, midi):
        pitch = track_pitch(tone(midi, 1.0), SR)
        assert np.nanmedian(pitch) == pytest.approx(midi, abs=0.1)

    def test_silence_is_unvoiced(self):
        pitch = track_pitch(np.zeros(SR, dtype=np.float32), SR)
        assert np.isnan(pitch).all()

    def test_receiver_hiss_is_unvoiced(self):
        hiss = 0.001 * np.random.default_rng(0).standard_normal(SR).astype(np.float32)
        assert np.isnan(track_pitch(hiss, SR)).all()


class TestFindNotes:
    def test_splits_a_melody_into_its_notes(self):
        notes = find_notes(track_pitch(melody(C_MAJOR_RUN, 8), SR))
        assert [round(n.pitch) for n in notes] == C_MAJOR_RUN

    def test_ignores_blips_shorter_than_a_note(self):
        assert not find_notes(track_pitch(tone(69, 0.08), SR))


class TestJudgePitchTrack:
    def test_in_tune_in_key_singing_scores_full_marks(self):
        result = score(melody(C_MAJOR_RUN, 60))
        assert (result.total, result.in_key, result.intonation) == (100, 100, 100)
        assert result.grade == "S"

    def test_wavering_notes_lose_intonation(self):
        cents = list(np.random.default_rng(1).uniform(-45, 45, 60))
        assert score(melody(C_MAJOR_RUN, 60, cents)).intonation < 50

    def test_consistently_detuned_singer_is_judged_against_their_own_tuning(self):
        # A track tuned to A432 puts everyone ~32 cents flat of A440.
        assert score(melody(C_MAJOR_RUN, 60, [-32] * 60)).intonation == 100

    def test_out_of_key_notes_lose_in_key(self):
        black_keys = [61, 63, 66, 68, 70]
        result = score(melody(black_keys, 60))
        assert result.in_key == 0
        assert result.intonation == 100

    def test_transpose_moves_the_key(self):
        d_major_run = [p + 2 for p in C_MAJOR_RUN]
        assert score(melody(d_major_run, 60), key="C", transpose=2).in_key == 100
        assert score(melody(d_major_run, 60), key="C", transpose=0).in_key < 100

    def test_unknown_key_scores_without_in_key(self):
        result = score(melody(C_MAJOR_RUN, 60), key=None)
        assert result.in_key is None
        assert result.total == 100

    def test_too_little_singing_gives_no_total(self):
        result = score(melody(C_MAJOR_RUN, 20), seconds=200)
        assert result.total is None
        assert result.grade is None

    def test_participation_scales_with_time_sung(self):
        # 30 s sung in a 200 s song: 15% of the 45% that earns full marks.
        assert score(melody(C_MAJOR_RUN, 60), seconds=200).participation == pytest.approx(33, abs=2)


class TestScoreRecording:
    def test_scores_the_busier_mic(self, tmp_path):
        sung = melody(C_MAJOR_RUN, 60)
        idle = np.zeros_like(sung)
        on_the_left = score_recording(write_wav(tmp_path / "r.wav", sung, idle), "C")
        on_the_right = score_recording(write_wav(tmp_path / "l.wav", idle, sung), "C")
        assert (on_the_left.singer.channel, on_the_left.second_mic) == ("left", None)
        assert (on_the_right.singer.channel, on_the_right.second_mic) == ("right", None)

    def test_two_singers_are_a_duet_scored_per_mic(self, tmp_path):
        in_key = melody(C_MAJOR_RUN, 60)
        out_of_key = melody([61, 63, 66, 68, 70], 60)  # only black keys: not in C
        scores = score_recording(write_wav(tmp_path / "duet.wav", in_key, out_of_key), "C")
        # Mic 1 (left) is the one that counts for the person who queued.
        assert scores.singer.channel == "left"
        assert scores.second_mic.channel == "right"
        assert scores.singer.in_key > scores.second_mic.in_key

    def test_a_duet_survives_mics_set_to_different_volumes(self, tmp_path):
        loud = melody(C_MAJOR_RUN, 60)
        quieter = melody([67, 69, 71, 72], 60) * 0.3  # about 10 dB lower
        scores = score_recording(write_wav(tmp_path / "duet.wav", loud, quieter), "C")
        assert scores.second_mic is not None

    def test_one_singer_leaking_into_the_other_mic_is_not_a_duet(self, tmp_path):
        sung = melody(C_MAJOR_RUN, 60)
        leak = sung * 0.03  # the same voice, about 30 dB quieter, from across the room
        scores = score_recording(write_wav(tmp_path / "solo.wav", sung, leak), "C")
        assert scores.singer.channel == "left"
        assert scores.second_mic is None

    def test_a_named_partner_is_scored_even_after_singing_very_little(self, tmp_path):
        # The partner only joined in for a few seconds: too little to judge,
        # but they are still on mic 2 rather than ignored.
        sung = melody(C_MAJOR_RUN, 60)
        brief = np.concatenate([melody(C_MAJOR_RUN, 10), np.zeros(len(sung) - 10 * 8000)])
        scores = score_recording(write_wav(tmp_path / "d.wav", sung, brief), "C", is_duet=True)
        assert scores.singer.total is not None
        assert scores.second_mic.channel == "right"
        assert scores.second_mic.total is None

    def test_a_named_partner_stays_on_mic_2_even_if_they_sang_most(self, tmp_path):
        sung = melody(C_MAJOR_RUN, 60)
        idle = np.zeros_like(sung)
        scores = score_recording(write_wav(tmp_path / "d.wav", idle, sung), "C", is_duet=True)
        assert scores.singer.channel == "left"
        assert scores.singer.total is None
        assert scores.second_mic.total is not None


class TestKeys:
    @pytest.mark.parametrize(
        "key, expected", [("A", (9, False)), ("F#m", (6, True)), ("Bb", (10, False))]
    )
    def test_parse_key(self, key, expected):
        assert parse_key(key) == expected

    def test_silence_has_no_key(self):
        """Not a guess of "C": a wrong key, once saved, would mark every
        performance of the song against it."""
        with pytest.raises(ValueError):
            detect_key(np.zeros(SR * 10, dtype=np.float32), SR)

    def test_parse_key_rejects_nonsense(self):
        with pytest.raises(ValueError):
            parse_key("H")

    @pytest.mark.parametrize(
        "chords, expected",
        [
            # I-IV-V-I in C major
            ([[48, 60, 64, 67], [53, 60, 65, 69], [55, 59, 62, 67], [48, 60, 64, 67]], "C"),
            # i-iv-V-i in A minor
            ([[45, 57, 60, 64], [50, 57, 62, 65], [52, 56, 59, 64], [45, 57, 60, 64]], "Am"),
        ],
    )
    def test_detect_key_of_a_chord_progression(self, chords, expected):
        audio = np.concatenate([sum(tone(n, 2.0) for n in chord) for chord in chords] * 4)
        assert detect_key(audio, SR) == expected


class TestMeasurementsShownOnScreen:
    """The score screen shows what was measured, so these must match the singing."""

    def test_in_tune_in_key_singing(self):
        result = score(melody(C_MAJOR_RUN, 60))  # 30 s of half-second notes
        assert result.share_in_key == pytest.approx(1.0)
        assert (result.notes_spot_on, result.notes_held) == (60, 60)
        assert result.recording_seconds == pytest.approx(30, abs=0.1)

    def test_sour_notes_are_not_spot_on(self):
        # One note in four 45 cents sharp, nearly halfway to the next note.
        result = score(melody(C_MAJOR_RUN, 60, cents_sharp=[0, 0, 0, 45] * 15))
        assert (result.notes_spot_on, result.notes_held) == (45, 60)

    def test_notes_off_the_song_lower_the_share_in_key(self):
        in_key = score(melody(C_MAJOR_RUN, 60))
        half_out = score(melody([60, 61, 64, 66], 60))  # C#, F# are not in C major
        assert half_out.share_in_key == pytest.approx(0.5, abs=0.05)
        assert half_out.share_in_key < in_key.share_in_key
