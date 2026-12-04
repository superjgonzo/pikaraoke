"""Tests for VocalCapture and ScoringController, with pw-record mocked."""

import os
import signal
import subprocess
import wave
import zipfile
from unittest.mock import MagicMock

import numpy as np
import pytest

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.play_history_manager import PlayHistoryManager
from pikaraoke.lib.preference_manager import PreferenceManager
from pikaraoke.lib.score_manager import ScoreManager
from pikaraoke.lib.scoring_controller import ScoringController
from pikaraoke.lib.singer_manager import SingerManager
from pikaraoke.lib.vocal_capture import VocalCapture
from pikaraoke.lib.vocal_scorer import PerformanceScore

SR = 16000
SONG = "/songs/Song---aaaaaaaaaaa.mp4"


def sung_wav(path: str) -> None:
    """What pw-record would leave behind: 30 s of in-key notes on the left mic."""
    t = np.arange(int(0.5 * SR)) / SR
    notes = [
        0.3 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t)
        for m in [60, 62, 64, 65, 67, 69, 71, 72] * 8
    ]
    left = np.concatenate(notes)
    pcm = (np.stack([left, np.zeros_like(left)], axis=1) * 32767).astype("<i2")
    with wave.Wave_write(path) as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


class FakeRecorder:
    """Stands in for subprocess.Popen: records the command, writes the WAV on stop."""

    def __init__(self, exits_early: bool = False):
        self.commands: list[list[str]] = []
        self.exits_early = exits_early

    def __call__(self, cmd, **_kwargs):
        self.commands.append(cmd)
        process = MagicMock()
        process.poll.return_value = 1 if self.exits_early else None
        process.returncode = 1 if self.exits_early else None

        def on_signal(sig):
            assert sig == signal.SIGINT
            sung_wav(cmd[-1])

        process.send_signal.side_effect = on_signal
        return process


@pytest.fixture
def recorder():
    return FakeRecorder()


@pytest.fixture
def capture(tmp_path, recorder):
    return VocalCapture(str(tmp_path / "recordings"), popen=recorder)


class TestVocalCapture:
    def test_records_the_chosen_source_at_16k_stereo(self, capture, recorder):
        assert capture.start("alsa_input.usb-Notepad")
        cmd = recorder.commands[0]
        assert cmd[:7] == ["pw-record", "--rate", "16000", "--channels", "2", "--format", "s16"]
        assert cmd[7:9] == ["--target", "alsa_input.usb-Notepad"]

    def test_default_source_when_no_device(self, capture, recorder):
        capture.start(None)
        assert "--target" not in recorder.commands[0]

    def test_second_start_keeps_the_running_recording(self, capture, recorder):
        capture.start(None)
        capture.start(None)
        assert len(recorder.commands) == 1

    def test_stop_returns_the_finished_wav(self, capture):
        capture.start(None)
        path = capture.stop()
        assert os.path.getsize(path) > 0
        assert not capture.is_recording

    def test_stop_without_recording(self, capture):
        assert capture.stop() is None

    def test_a_recorder_that_died_yields_nothing(self, tmp_path):
        capture = VocalCapture(str(tmp_path / "r"), popen=FakeRecorder(exits_early=True))
        capture.start(None)
        assert capture.stop() is None
        assert os.listdir(tmp_path / "r") == []

    def test_a_missing_recorder_is_not_fatal(self, tmp_path):
        def missing(*_args, **_kwargs):
            raise FileNotFoundError("pw-record")

        capture = VocalCapture(str(tmp_path / "r"), popen=missing)
        assert not capture.start(None)
        assert os.listdir(tmp_path / "r") == []

    def test_discard_deletes_the_recording(self, capture, tmp_path):
        capture.start(None)
        capture.discard()
        assert os.listdir(tmp_path / "recordings") == []

    def test_leftovers_from_a_crash_are_cleared(self, tmp_path):
        folder = tmp_path / "recordings"
        folder.mkdir()
        (folder / "old.wav").write_bytes(b"x")
        VocalCapture(str(folder))
        assert os.listdir(folder) == []


@pytest.fixture
def db(tmp_path):
    d = KaraokeDatabase(str(tmp_path / "test.db"))
    d.insert_songs([{"file_path": SONG, "youtube_id": "aaaaaaaaaaa", "format": "mp4"}])
    yield d
    d.close()


@pytest.fixture
def events():
    return EventSystem()


@pytest.fixture
def preferences(tmp_path):
    prefs = PreferenceManager(str(tmp_path / "config.ini"))
    prefs.set("enable_scoring", True)
    return prefs


@pytest.fixture
def history(db, events):
    return PlayHistoryManager(db=db, events=events, singers=SingerManager(db, events, lambda p: p))


@pytest.fixture
def scores(db, history):
    return ScoreManager(db)


@pytest.fixture
def now_playing():
    return {"file": SONG, "user": "Ana", "semitones": 0}


@pytest.fixture
def controller(db, scores, history, preferences, events, capture, now_playing, monkeypatch):
    monkeypatch.setattr(VocalCapture, "available", staticmethod(lambda: True))
    return ScoringController(
        db=db,
        scores=scores,
        history=history,
        preferences=preferences,
        events=events,
        capture=capture,
        get_now_playing=lambda: (
            now_playing["file"],
            now_playing["user"],
            now_playing["semitones"],
        ),
        run_in_thread=lambda func, args: func(*args),
        spawn=lambda func: func(),
    )


def start_performance(events, history, db):
    events.emit("playback_started")
    song_id = db.get_song_identity(SONG)[0]
    history.record_play(song_id, "aaaaaaaaaaa", "Ana", "Song")
    return song_id


class TestScoringController:
    def test_scores_and_stores_the_performance(self, controller, events, history, db, scores):
        song_id = start_performance(events, history, db)
        scores.set_song_key(song_id, "C")

        result = controller.finish()

        assert result["total"] == 100
        assert result["grade"] == "S"
        stored = scores.get(history.current_play_id)
        assert (stored["total"], stored["mic_channel"]) == (100, "left")

    def test_recording_is_deleted_after_scoring(self, controller, events, history, db, tmp_path):
        start_performance(events, history, db)
        controller.finish()
        assert os.listdir(tmp_path / "recordings") == []

    def test_disabled_records_nothing(self, controller, events, preferences, recorder):
        preferences.set("enable_scoring", False)
        events.emit("playback_started")
        assert recorder.commands == []
        assert controller.finish() is None

    def test_scoring_device_preference_is_the_target(
        self, controller, events, preferences, recorder
    ):
        preferences.set("scoring_device", "alsa_input.usb-Notepad")
        events.emit("playback_started")
        assert recorder.commands[0][7:9] == ["--target", "alsa_input.usb-Notepad"]

    def test_transpose_starts_a_fresh_recording(
        self, controller, events, recorder, capture, tmp_path
    ):
        """A transpose replays the song from the top in a new key, so what was
        sung before it is an abandoned attempt that must not be judged."""
        events.emit("playback_started")
        abandoned = recorder.commands[0][-1]
        events.emit("song_ended", "transpose")
        events.emit("playback_started")
        assert capture.is_recording
        assert len(recorder.commands) == 2
        assert not os.path.exists(abandoned)

    def test_skip_discards_the_recording(self, controller, events, capture, tmp_path):
        events.emit("playback_started")
        events.emit("song_ended", "skip")
        assert not capture.is_recording
        assert os.listdir(tmp_path / "recordings") == []

    def test_transpose_is_scored_in_the_new_key(
        self, controller, events, history, db, scores, now_playing
    ):
        song_id = start_performance(events, history, db)
        # The recording is C major; a song in A# transposed up 2 is in C.
        scores.set_song_key(song_id, "A#")
        now_playing["semitones"] = 2
        assert controller.finish()["in_key"] == 100

    def test_first_score_is_not_a_personal_best(self, controller, events, history, db):
        start_performance(events, history, db)
        assert controller.finish()["personal_best"] is False

    def test_beating_your_best_is_flagged(self, controller, events, history, db, scores):
        start_performance(events, history, db)
        scores.save(history.current_play_id, PerformanceScore(60, None, 60, 60, 30.0, "left"))
        events.emit("song_ended", "complete")

        song_id = start_performance(events, history, db)
        scores.set_song_key(song_id, "C")
        assert controller.finish()["personal_best"] is True

    def test_score_stays_with_its_play_when_the_song_moves_on(
        self, db, scores, history, preferences, events, capture, now_playing, monkeypatch
    ):
        """A skip landing while the scorer runs must neither lose the score nor
        hand it to whoever is up next."""
        monkeypatch.setattr(VocalCapture, "available", staticmethod(lambda: True))

        def skip_mid_scoring(func, args):
            events.emit("song_ended", "skip")
            now_playing.update(file=None, user="Ben", semitones=5)
            return func(*args)

        controller = ScoringController(
            db=db,
            scores=scores,
            history=history,
            preferences=preferences,
            events=events,
            capture=capture,
            get_now_playing=lambda: (
                now_playing["file"],
                now_playing["user"],
                now_playing["semitones"],
            ),
            run_in_thread=skip_mid_scoring,
            spawn=lambda func: func(),
        )
        start_performance(events, history, db)
        play_id = history.current_play_id

        assert controller.finish()["total"] is not None
        assert history.current_play_id is None
        assert scores.get(play_id)["total"] is not None

    def test_shutdown_stops_and_deletes_the_recording(self, controller, events, capture, tmp_path):
        events.emit("playback_started")
        controller.shutdown()
        assert not capture.is_recording
        assert os.listdir(tmp_path / "recordings") == []

    def test_unreadable_recording_scores_nothing(self, controller, events, capture, monkeypatch):
        events.emit("playback_started")
        monkeypatch.setattr(
            "pikaraoke.lib.scoring_controller.score_recording",
            MagicMock(side_effect=EOFError("truncated")),
        )
        assert controller.finish() is None


class TestKeyDetection:
    def test_queued_song_gets_its_key(self, controller, events, db, scores, monkeypatch):
        monkeypatch.setattr(
            "pikaraoke.lib.scoring_controller.decode_mono", lambda path, rate: np.zeros(1)
        )
        monkeypatch.setattr("pikaraoke.lib.scoring_controller.detect_key", lambda s, r: "F#m")
        events.emit("song_queued", SONG)
        assert scores.get_song_key(db.get_song_identity(SONG)[0]) == "F#m"

    def test_known_key_is_not_detected_again(self, controller, events, db, scores, monkeypatch):
        scores.set_song_key(db.get_song_identity(SONG)[0], "A")
        decode = MagicMock()
        monkeypatch.setattr("pikaraoke.lib.scoring_controller.decode_mono", decode)
        events.emit("song_queued", SONG)
        decode.assert_not_called()

    def test_zipped_cdg_is_decoded_from_the_mp3_inside(
        self, db, scores, controller, events, monkeypatch, tmp_path
    ):
        archive = tmp_path / "Song---bbbbbbbbbbb.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("Song.cdg", b"graphics")
            z.writestr("Song.mp3", b"mp3 bytes")
        db.insert_songs([{"file_path": str(archive), "youtube_id": None, "format": "zip"}])
        decode = MagicMock(return_value=np.zeros(1))
        monkeypatch.setattr("pikaraoke.lib.scoring_controller.decode_mono", decode)
        monkeypatch.setattr("pikaraoke.lib.scoring_controller.detect_key", lambda s, r: "D")

        events.emit("song_queued", str(archive))

        assert decode.call_args.args[0] == "pipe:0"
        assert decode.call_args.kwargs["data"] == b"mp3 bytes"
        assert scores.get_song_key(db.get_song_identity(str(archive))[0]) == "D"

    def test_undecodable_song_is_skipped(self, controller, events, db, scores, monkeypatch):
        monkeypatch.setattr(
            "pikaraoke.lib.scoring_controller.decode_mono",
            MagicMock(side_effect=subprocess.CalledProcessError(1, "ffmpeg")),
        )
        events.emit("song_queued", SONG)
        assert scores.get_song_key(db.get_song_identity(SONG)[0]) is None
