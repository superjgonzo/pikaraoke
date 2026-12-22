"""Tests for MicRecorder and ScoringController, with a fake pw-record."""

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
from pikaraoke.lib.singer_manager import SingerManager
from pikaraoke.lib.singing_scores.controller import (
    ScoringController,
    _played_mp3_in_zip,
)
from pikaraoke.lib.singing_scores.judging import PerformanceScore
from pikaraoke.lib.singing_scores.recorder import MicRecorder
from pikaraoke.lib.singing_scores.storage import ScoreManager

SR = 16000
SONG = "/songs/Song---aaaaaaaaaaa.mp4"


def sung_wav(path: str, duet: bool = False) -> None:
    """What pw-record would leave behind: 32 s of in-key notes on the left mic
    (a C major scale, 8 times over, half a second per note). With duet, the
    right mic sings the scale too, from the top down."""
    t = np.arange(int(0.5 * SR)) / SR

    def scale(notes: list[int]) -> np.ndarray:
        return np.concatenate(
            [0.3 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in notes * 8]
        )

    left = scale([60, 62, 64, 65, 67, 69, 71, 72])
    right = scale([72, 71, 69, 67, 65, 64, 62, 60]) if duet else np.zeros_like(left)
    pcm = (np.stack([left, right], axis=1) * 32767).astype("<i2")
    with wave.Wave_write(path) as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())


class FakeRecorder:
    """Stands in for subprocess.Popen: records the command, writes the WAV on stop."""

    def __init__(self, exits_early: bool = False, duet: bool = False):
        self.commands: list[list[str]] = []
        self.exits_early = exits_early
        self.duet = duet

    def __call__(self, cmd, **_kwargs):
        self.commands.append(cmd)
        process = MagicMock()
        process.poll.return_value = 1 if self.exits_early else None
        process.returncode = 1 if self.exits_early else None

        def on_signal(sig):
            assert sig == signal.SIGINT
            sung_wav(cmd[-1], duet=self.duet)

        process.send_signal.side_effect = on_signal
        return process


@pytest.fixture
def fake_pw_record():
    return FakeRecorder()


@pytest.fixture
def mic_recorder(tmp_path, fake_pw_record):
    return MicRecorder(str(tmp_path / "recordings"), start_process=fake_pw_record)


class TestMicRecorder:
    def test_records_the_chosen_source_at_16k_stereo(self, mic_recorder, fake_pw_record):
        assert mic_recorder.start("alsa_input.usb-Notepad")
        cmd = fake_pw_record.commands[0]
        assert cmd[:7] == ["pw-record", "--rate", "16000", "--channels", "2", "--format", "s16"]
        assert cmd[7:9] == ["--target", "alsa_input.usb-Notepad"]

    def test_default_source_when_no_device(self, mic_recorder, fake_pw_record):
        mic_recorder.start(None)
        assert "--target" not in fake_pw_record.commands[0]

    def test_second_start_keeps_the_running_recording(self, mic_recorder, fake_pw_record):
        mic_recorder.start(None)
        mic_recorder.start(None)
        assert len(fake_pw_record.commands) == 1

    def test_stop_returns_the_finished_wav(self, mic_recorder):
        mic_recorder.start(None)
        path = mic_recorder.stop()
        assert os.path.getsize(path) > 0
        assert not mic_recorder.is_recording

    def test_stop_without_recording(self, mic_recorder):
        assert mic_recorder.stop() is None

    def test_a_recorder_that_died_yields_nothing(self, tmp_path):
        mic_recorder = MicRecorder(
            str(tmp_path / "r"), start_process=FakeRecorder(exits_early=True)
        )
        mic_recorder.start(None)
        assert mic_recorder.stop() is None
        assert os.listdir(tmp_path / "r") == []

    def test_a_missing_recorder_is_not_fatal(self, tmp_path):
        def missing(*_args, **_kwargs):
            raise FileNotFoundError("pw-record")

        mic_recorder = MicRecorder(str(tmp_path / "r"), start_process=missing)
        assert not mic_recorder.start(None)
        assert os.listdir(tmp_path / "r") == []

    def test_any_failure_to_start_is_not_fatal(self, tmp_path):
        # The crash seen on the Pi: the launcher itself was broken, which is
        # not an OSError. The song must still play.
        def broken(*_args, **_kwargs):
            raise TypeError("'NoneType' object is not callable")

        mic_recorder = MicRecorder(str(tmp_path / "r"), start_process=broken)
        assert not mic_recorder.start(None)
        assert os.listdir(tmp_path / "r") == []

    def test_the_launcher_is_looked_up_when_recording_starts(self, tmp_path, monkeypatch):
        # gevent replaces subprocess.Popen after this module is loaded, so a
        # recorder built earlier must still use the replacement.
        mic_recorder = MicRecorder(str(tmp_path / "r"))
        replacement = FakeRecorder()
        monkeypatch.setattr("pikaraoke.lib.singing_scores.recorder.subprocess.Popen", replacement)
        assert mic_recorder.start(None)
        assert mic_recorder.is_recording

    def test_discard_deletes_the_recording(self, mic_recorder, tmp_path):
        mic_recorder.start(None)
        mic_recorder.discard()
        assert os.listdir(tmp_path / "recordings") == []

    def test_leftovers_from_a_crash_are_cleared(self, tmp_path):
        folder = tmp_path / "recordings"
        folder.mkdir()
        (folder / "old.wav").write_bytes(b"x")
        MicRecorder(str(folder))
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
def controller(db, scores, history, preferences, events, mic_recorder, now_playing, monkeypatch):
    monkeypatch.setattr(MicRecorder, "available", staticmethod(lambda: True))
    return ScoringController(
        db=db,
        scores=scores,
        history=history,
        preferences=preferences,
        events=events,
        recorder=mic_recorder,
        get_now_playing=lambda: (
            now_playing["file"],
            now_playing["user"],
            now_playing["semitones"],
        ),
        get_partner=lambda: now_playing.get("partner"),
        run_in_thread=lambda func, args: func(*args),
        run_in_background=lambda func: func(),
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
        assert result["second_mic"] is None
        # The measurements behind it, for the score screen to show.
        assert result["measured"] == {
            "seconds_sung": 32,
            # No song length known here, so the recording's length stands in.
            "song_seconds": 32,
            "notes_held": 64,
            "notes_spot_on": 64,
            "percent_in_key": 100,
        }

    def test_the_song_length_shown_is_the_songs_not_the_recordings(
        self, db, scores, history, preferences, events, mic_recorder, now_playing, monkeypatch
    ):
        """The recording keeps going while a song is paused, so it can be longer
        than the song. The screen gets the song's own length when known."""
        monkeypatch.setattr(MicRecorder, "available", staticmethod(lambda: True))
        controller = ScoringController(
            db=db,
            scores=scores,
            history=history,
            preferences=preferences,
            events=events,
            recorder=mic_recorder,
            get_now_playing=lambda: (now_playing["file"], now_playing["user"], 0),
            get_song_length=lambda: 220,
            run_in_thread=lambda func, args: func(*args),
            run_in_background=lambda func: None,
        )
        start_performance(events, history, db)
        assert controller.finish()["measured"]["song_seconds"] == 220

    def test_a_duet_shows_both_mics_and_saves_mic_1(
        self, controller, events, history, db, scores, fake_pw_record
    ):
        fake_pw_record.duet = True
        song_id = start_performance(events, history, db)
        scores.set_song_key(song_id, "C")

        result = controller.finish()

        assert result["total"] == 100
        assert result["second_mic"]["total"] == 100
        # Only mic 1's score is saved; nobody is known to have held mic 2.
        play_id = history.current_play_id
        assert scores.get(play_id)["mic_channel"] == "left"
        assert scores.get_duet_partner(play_id) is None
        assert (result["singer"], result["second_mic"]["singer"]) == ("Ana", None)
        assert result["together"] is None

    def test_a_named_partner_gets_their_score_saved(
        self, controller, events, history, db, scores, fake_pw_record, now_playing
    ):
        fake_pw_record.duet = True
        now_playing["partner"] = "Ben"
        song_id = start_performance(events, history, db)
        scores.set_song_key(song_id, "C")

        result = controller.finish()

        # Both names, and their team score, for the screen.
        assert (result["singer"], result["second_mic"]["singer"]) == ("Ana", "Ben")
        assert result["together"] == 100
        # Mic 2's score is saved for Ben, so it counts on the leaderboards.
        partner = scores.get_duet_partner(history.current_play_id)
        assert (partner["singer"], partner["total"]) == ("Ben", 100)

    def test_a_named_partner_who_barely_sang_is_saved_unjudged(
        self, controller, events, history, db, scores, fake_pw_record, now_playing
    ):
        # Only mic 1 had singing; Ben was named but didn't really join in.
        now_playing["partner"] = "Ben"
        song_id = start_performance(events, history, db)
        scores.set_song_key(song_id, "C")

        result = controller.finish()

        assert result["second_mic"]["total"] is None
        assert result["together"] is None
        assert scores.get_duet_partner(history.current_play_id)["total"] is None

    def test_recording_is_deleted_after_scoring(self, controller, events, history, db, tmp_path):
        start_performance(events, history, db)
        controller.finish()
        assert os.listdir(tmp_path / "recordings") == []

    def test_disabled_records_nothing(self, controller, events, preferences, fake_pw_record):
        preferences.set("enable_scoring", False)
        events.emit("playback_started")
        assert fake_pw_record.commands == []
        assert controller.finish() is None

    def test_scoring_device_preference_is_the_target(
        self, controller, events, preferences, fake_pw_record
    ):
        preferences.set("scoring_device", "alsa_input.usb-Notepad")
        events.emit("playback_started")
        assert fake_pw_record.commands[0][7:9] == ["--target", "alsa_input.usb-Notepad"]

    def test_transpose_starts_a_fresh_recording(
        self, controller, events, fake_pw_record, mic_recorder, tmp_path
    ):
        """A transpose replays the song from the top in a new key, so what was
        sung before it is an abandoned attempt that must not be judged."""
        events.emit("playback_started")
        abandoned = fake_pw_record.commands[0][-1]
        events.emit("song_ended", "transpose")
        events.emit("playback_started")
        assert mic_recorder.is_recording
        assert len(fake_pw_record.commands) == 2
        assert not os.path.exists(abandoned)

    def test_skip_discards_the_recording(self, controller, events, mic_recorder, tmp_path):
        events.emit("playback_started")
        events.emit("song_ended", "skip")
        assert not mic_recorder.is_recording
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
        self, db, scores, history, preferences, events, mic_recorder, now_playing, monkeypatch
    ):
        """A skip landing while the scorer runs must neither lose the score nor
        hand it to whoever is up next."""
        monkeypatch.setattr(MicRecorder, "available", staticmethod(lambda: True))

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
            recorder=mic_recorder,
            get_now_playing=lambda: (
                now_playing["file"],
                now_playing["user"],
                now_playing["semitones"],
            ),
            run_in_thread=skip_mid_scoring,
            run_in_background=lambda func: func(),
        )
        start_performance(events, history, db)
        play_id = history.current_play_id

        assert controller.finish()["total"] is not None
        assert history.current_play_id is None
        assert scores.get(play_id)["total"] is not None

    @pytest.mark.parametrize("change", ["rename", "merge"])
    def test_a_partner_renamed_or_merged_while_scoring_gets_the_score(
        self,
        db,
        scores,
        history,
        preferences,
        events,
        mic_recorder,
        fake_pw_record,
        now_playing,
        monkeypatch,
        change,
    ):
        """Scoring waits, and meanwhile the partner's name can change. The
        score must go to who they are now, not bring back the old name."""
        monkeypatch.setattr(MicRecorder, "available", staticmethod(lambda: True))
        fake_pw_record.duet = True
        now_playing["partner"] = "Bne"
        singers = history.singers
        if change == "merge":
            singers.get_or_create("Ben")

        def change_name_mid_scoring(func, args):
            if change == "rename":
                singers.rename("Bne", "Ben")
            else:
                singers.merge("Bne", "Ben")
            return func(*args)

        controller = ScoringController(
            db=db,
            scores=scores,
            history=history,
            preferences=preferences,
            events=events,
            recorder=mic_recorder,
            get_now_playing=lambda: (now_playing["file"], now_playing["user"], 0),
            get_partner=lambda: now_playing["partner"],
            run_in_thread=change_name_mid_scoring,
            run_in_background=lambda func: func(),
        )
        start_performance(events, history, db)

        result = controller.finish()

        assert scores.get_duet_partner(history.current_play_id)["singer"] == "Ben"
        assert result["second_mic"]["singer"] == "Ben"
        if change == "rename":
            # The old name isn't brought back as a new singer.
            assert singers.find("Bne") is None

    def test_shutdown_stops_and_deletes_the_recording(
        self, controller, events, mic_recorder, tmp_path
    ):
        events.emit("playback_started")
        controller.shutdown()
        assert not mic_recorder.is_recording
        assert os.listdir(tmp_path / "recordings") == []

    def test_unreadable_recording_scores_nothing(
        self, controller, events, mic_recorder, monkeypatch
    ):
        events.emit("playback_started")
        monkeypatch.setattr(
            "pikaraoke.lib.singing_scores.controller.score_recording",
            MagicMock(side_effect=EOFError("truncated")),
        )
        assert controller.finish() is None


class TestKeyDetection:
    def test_queued_song_gets_its_key(self, controller, events, db, scores, monkeypatch):
        monkeypatch.setattr(
            "pikaraoke.lib.singing_scores.controller.decode_to_mono", lambda path, rate: np.zeros(1)
        )
        monkeypatch.setattr(
            "pikaraoke.lib.singing_scores.controller.detect_key", lambda s, r: "F#m"
        )
        events.emit("song_queued", SONG)
        assert scores.get_song_key(db.get_song_identity(SONG)[0]) == "F#m"

    def test_known_key_is_not_detected_again(self, controller, events, db, scores, monkeypatch):
        scores.set_song_key(db.get_song_identity(SONG)[0], "A")
        decode = MagicMock()
        monkeypatch.setattr("pikaraoke.lib.singing_scores.controller.decode_to_mono", decode)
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
        monkeypatch.setattr("pikaraoke.lib.singing_scores.controller.decode_to_mono", decode)
        monkeypatch.setattr("pikaraoke.lib.singing_scores.controller.detect_key", lambda s, r: "D")

        events.emit("song_queued", str(archive))

        assert decode.call_args.args[0] == "pipe:0"
        assert decode.call_args.kwargs["data"] == b"mp3 bytes"
        assert scores.get_song_key(db.get_song_identity(str(archive))[0]) == "D"

    def test_zipped_cdg_uses_the_mp3_that_playback_plays(self):
        """Playback only plays an mp3 with a same-named .cdg beside it, so an
        extra mp3 in the zip (listed first here) must not be analysed instead."""
        names = ["Bonus track.mp3", "Song.cdg", "Song.mp3", "extras/Other.mp3"]
        assert _played_mp3_in_zip(names) == "Song.mp3"

    @pytest.mark.parametrize(
        "names",
        [
            ["Song.mp3", "Other.cdg"],  # no matching pair: playback fails too
            ["A.mp3", "A.cdg", "B.mp3", "B.cdg"],  # two pairs: unclear which plays
            ["folder/Song.mp3", "folder/Song.cdg"],  # playback only looks at the top
        ],
    )
    def test_zipped_cdg_without_one_clear_track_gets_no_key(self, names):
        with pytest.raises(ValueError):
            _played_mp3_in_zip(names)

    def test_undecodable_song_is_skipped(self, controller, events, db, scores, monkeypatch):
        monkeypatch.setattr(
            "pikaraoke.lib.singing_scores.controller.decode_to_mono",
            MagicMock(side_effect=subprocess.CalledProcessError(1, "ffmpeg")),
        )
        events.emit("song_queued", SONG)
        assert scores.get_song_key(db.get_song_identity(SONG)[0]) is None
