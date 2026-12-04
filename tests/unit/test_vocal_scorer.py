"""Tests for heuristic singing scores, driven by synthetic signals."""

import wave

import numpy as np
import pytest

from pikaraoke.lib import vocal_scorer as vs

SR = 16000
C_MAJOR_RUN = [60, 62, 64, 65, 67, 69, 71, 72]


def tone(midi: float, seconds: float, cents: float = 0.0) -> np.ndarray:
    """A voice-like tone: a fundamental plus falling harmonics."""
    t = np.arange(int(seconds * SR)) / SR
    f0 = 440 * 2 ** ((midi - 69 + cents / 100) / 12)
    return sum(0.2 / k * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 6)).astype(np.float32)


def melody(pitches: list[int], count: int, cents: list[float] | None = None) -> np.ndarray:
    """count half-second notes cycling through pitches."""
    return np.concatenate(
        [tone(pitches[i % len(pitches)], 0.5, cents[i] if cents else 0.0) for i in range(count)]
    )


def score(signal: np.ndarray, key: str | None = "C", semitones: int = 0, duration=None):
    pitch = vs.track_pitch(signal, SR)
    return vs.score_pitch_track(pitch, duration or len(signal) / SR, key, semitones, "left")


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
        pitch = vs.track_pitch(tone(midi, 1.0), SR)
        assert np.nanmedian(pitch) == pytest.approx(midi, abs=0.1)

    def test_silence_is_unvoiced(self):
        pitch = vs.track_pitch(np.zeros(SR, dtype=np.float32), SR)
        assert np.isnan(pitch).all()

    def test_receiver_hiss_is_unvoiced(self):
        hiss = 0.001 * np.random.default_rng(0).standard_normal(SR).astype(np.float32)
        assert np.isnan(vs.track_pitch(hiss, SR)).all()


class TestFindNotes:
    def test_splits_a_melody_into_its_notes(self):
        notes = vs.find_notes(vs.track_pitch(melody(C_MAJOR_RUN, 8), SR))
        assert [round(n.pitch) for n in notes] == C_MAJOR_RUN

    def test_ignores_blips_shorter_than_a_note(self):
        assert not vs.find_notes(vs.track_pitch(tone(69, 0.08), SR))


class TestScorePitchTrack:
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
        assert score(melody(d_major_run, 60), key="C", semitones=2).in_key == 100
        assert score(melody(d_major_run, 60), key="C", semitones=0).in_key < 100

    def test_unknown_key_scores_without_in_key(self):
        result = score(melody(C_MAJOR_RUN, 60), key=None)
        assert result.in_key is None
        assert result.total == 100

    def test_too_little_singing_gives_no_total(self):
        result = score(melody(C_MAJOR_RUN, 20), duration=200)
        assert result.total is None
        assert result.grade is None

    def test_participation_scales_with_time_sung(self):
        # 30 s sung in a 200 s song: 15% of the 45% that earns full marks.
        assert score(melody(C_MAJOR_RUN, 60), duration=200).participation == pytest.approx(
            33, abs=2
        )


class TestScoreRecording:
    def test_scores_the_busier_mic(self, tmp_path):
        sung = melody(C_MAJOR_RUN, 60)
        idle = np.zeros_like(sung)
        assert vs.score_recording(write_wav(tmp_path / "r.wav", sung, idle), "C").channel == "left"
        assert vs.score_recording(write_wav(tmp_path / "l.wav", idle, sung), "C").channel == "right"


class TestKeys:
    @pytest.mark.parametrize(
        "key, expected", [("A", (9, False)), ("F#m", (6, True)), ("Bb", (10, False))]
    )
    def test_parse_key(self, key, expected):
        assert vs.parse_key(key) == expected

    def test_parse_key_rejects_nonsense(self):
        with pytest.raises(ValueError):
            vs.parse_key("H")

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
        assert vs.detect_key(audio, SR) == expected
