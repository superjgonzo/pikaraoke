"""Ties singing scores to the song lifecycle: record, judge, store."""

import logging
import subprocess
import wave
import zipfile
from collections import deque
from typing import Any, Callable

import gevent

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.play_history_manager import PlayHistoryManager
from pikaraoke.lib.preference_manager import PreferenceManager
from pikaraoke.lib.score_manager import ScoreManager
from pikaraoke.lib.vocal_capture import VocalCapture, remove_recording
from pikaraoke.lib.vocal_scorer import decode_mono, detect_key, score_recording

_KEY_SAMPLE_RATE = 16000


def _in_thread(func: Callable, args: tuple) -> Any:
    """Run CPU-bound numpy work on a real thread, so the gevent loop keeps serving."""
    return gevent.get_hub().threadpool.apply(func, args)


class ScoringController:
    """Records each performance and scores it when the score screen asks.

    The score screen runs before the song is reported ended, so scoring is
    pulled by the player (finish()) rather than pushed from song_ended; the drum
    roll covers the seconds it takes. Every failure leaves the song unscored and
    playback untouched.
    """

    def __init__(
        self,
        db: KaraokeDatabase,
        scores: ScoreManager,
        history: PlayHistoryManager,
        preferences: PreferenceManager,
        events: EventSystem,
        capture: VocalCapture,
        get_now_playing: Callable[[], tuple[str | None, str | None, int]],
        run_in_thread: Callable = _in_thread,
        spawn: Callable = gevent.spawn,
    ) -> None:
        """
        Args:
            get_now_playing: Returns (file_path, singer, semitones) of the song
                on screen.
            run_in_thread: Runs func(*args) off the event loop; injectable for tests.
            spawn: Starts background work; injectable for tests.
        """
        self._db = db
        self._scores = scores
        self._history = history
        self._preferences = preferences
        self._capture = capture
        self._get_now_playing = get_now_playing
        self._run_in_thread = run_in_thread
        self._spawn = spawn
        self._key_queue: deque[str] = deque()
        self._detecting = False
        events.on("playback_started", self._on_playback_started)
        events.on("song_ended", self._on_song_ended)
        events.on("song_queued", self._on_song_queued)

    @property
    def enabled(self) -> bool:
        return (
            bool(self._preferences.get_or_default("enable_scoring")) and self._capture.available()
        )

    def _on_playback_started(self) -> None:
        if not self.enabled:
            return
        device = self._preferences.get_or_default("scoring_device") or None
        self._capture.start(device)
        file_path, _, _ = self._get_now_playing()
        if file_path:
            self._queue_key_detection(file_path)

    def _on_song_ended(self, _reason: str | None = None) -> None:
        # Still recording means nothing asked for a score, so throw it away. That
        # includes a transpose or restart: both replay the song from the top, so
        # what was sung so far was an abandoned attempt, in what may now be the
        # wrong key. The replay's playback_started begins a fresh recording.
        self._capture.discard()

    def _on_song_queued(self, song_path: str) -> None:
        if self.enabled:
            self._queue_key_detection(song_path)

    def shutdown(self) -> None:
        """Stop and delete any recording in progress, so pw-record does not
        outlive PiKaraoke and keep the microphones open."""
        self._capture.discard()

    def finish(self) -> dict | None:
        """Stop recording the current song, score it and store the score.

        Returns the score for the score screen, or None when there is nothing to
        score (scoring off, recording failed) so the screen can say so.
        """
        # Pin down whose performance this is before anything that yields: the
        # recorder's stop and the scoring thread give a skip, or the next song,
        # the chance to move the now-playing state and the current play on.
        play_id = self._history.current_play_id
        file_path, singer, semitones = self._get_now_playing()
        path = self._capture.stop()
        if path is None:
            return None
        song_id = self._db.get_song_identity(file_path)[0] if file_path else None
        key = self._scores.get_song_key(song_id) if song_id else None
        try:
            result = self._run_in_thread(score_recording, (path, key, semitones))
        except (OSError, EOFError, ValueError, wave.Error) as e:
            logging.error(f"Could not score the recording: {e}")
            return None
        finally:
            remove_recording(path)

        previous_best = None
        if play_id is not None:
            self._scores.save(play_id, result)
            if singer:
                previous_best = self._scores.get_personal_best(singer, exclude_play_id=play_id)
        logging.info(
            f"Scored {singer} on {file_path}: {result.total} (key {key}, {semitones:+d} st)"
        )
        return {
            "total": result.total,
            "grade": result.grade,
            "in_key": result.in_key,
            "intonation": result.intonation,
            "participation": result.participation,
            "personal_best": (
                result.total is not None
                and previous_best is not None
                and result.total > previous_best
            ),
        }

    def _queue_key_detection(self, file_path: str) -> None:
        """Detect a song's key in the background, once, ahead of its scoring."""
        song_id = self._db.get_song_identity(file_path)[0]
        if song_id is None or self._scores.get_song_key(song_id) is not None:
            return
        if file_path in self._key_queue:
            return
        self._key_queue.append(file_path)
        if not self._detecting:
            self._detecting = True
            self._spawn(self._drain_key_queue)

    def _drain_key_queue(self) -> None:
        # One song at a time: decoding competes with a live transcode on a Pi.
        try:
            while self._key_queue:
                self._detect_key(self._key_queue.popleft())
        finally:
            self._detecting = False

    def _detect_key(self, file_path: str) -> None:
        song_id = self._db.get_song_identity(file_path)[0]
        if song_id is None or self._scores.get_song_key(song_id) is not None:
            return
        try:
            # Decoding stays on the loop (a cooperative subprocess); only the
            # numpy analysis needs a thread.
            samples = _decode_song_audio(file_path)
            key = self._run_in_thread(detect_key, (samples, _KEY_SAMPLE_RATE))
        except (subprocess.CalledProcessError, OSError, ValueError, zipfile.BadZipFile) as e:
            logging.warning(f"Could not detect the key of {file_path}: {e}")
            return
        self._scores.set_song_key(song_id, key)
        logging.info(f"Detected key {key} for {file_path}")


def _decode_song_audio(file_path: str) -> Any:
    """A song's backing audio as mono samples, including a zipped CDG's mp3.

    ffmpeg cannot open a zip, so the mp3 inside is read out and piped to it,
    rather than extracted to disk the way playback's FileResolver does.
    """
    if not file_path.casefold().endswith(".zip"):
        return decode_mono(file_path, _KEY_SAMPLE_RATE)
    with zipfile.ZipFile(file_path) as archive:
        mp3s = [name for name in archive.namelist() if name.casefold().endswith(".mp3")]
        if not mp3s:
            raise ValueError("no mp3 inside the zip")
        return decode_mono("pipe:0", _KEY_SAMPLE_RATE, data=archive.read(mp3s[0]))
