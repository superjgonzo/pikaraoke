"""Connects singing scores to the song lifecycle: record, judge, store.

When things happen:

  song starts        start recording the mics; look up the song's key in the
                     background if it isn't known yet
  score screen asks  finish(): stop recording, score it, save it, and return
                     the score to show on screen
  song ends          throw away any recording nobody asked to score (a skip,
                     or a restart or transpose, which replays from the top)
  song is queued     look up its key in the background, ready for its turn

The score screen asks *before* the song is reported as ended, which is why
scoring happens in finish() rather than on "song ends". The screen's drum
roll covers the few seconds scoring takes.

If anything goes wrong, the song simply goes unscored. Playback is never
affected.
"""

import logging
import os
import subprocess
import wave
import zipfile
from collections import deque
from typing import Any, Callable

import gevent
import numpy as np

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.play_history_manager import PlayHistoryManager
from pikaraoke.lib.preference_manager import PreferenceManager
from pikaraoke.lib.singing_scores.audio import decode_to_mono
from pikaraoke.lib.singing_scores.judging import PerformanceScore, score_recording
from pikaraoke.lib.singing_scores.keys import KEY_SAMPLE_RATE, detect_key
from pikaraoke.lib.singing_scores.recorder import MicRecorder, delete_recording
from pikaraoke.lib.singing_scores.storage import ScoreManager, together_score

# Problems that mean "this recording can't be scored", rather than a bug.
_UNREADABLE_RECORDING = (OSError, EOFError, ValueError, wave.Error)
# Problems that mean "this song's key can't be detected", rather than a bug.
_UNDECODABLE_SONG = (subprocess.CalledProcessError, OSError, ValueError, zipfile.BadZipFile)


def run_in_worker_thread(func: Callable, args: tuple) -> Any:
    """Run func(*args) on a separate thread and wait for its result.

    PiKaraoke serves its web pages from a single event loop (gevent). Number
    crunching run directly on that loop would freeze every page until it
    finished; on a worker thread, pages keep working while it runs.
    """
    return gevent.get_hub().threadpool.apply(func, args)


class ScoringController:
    """Records each performance and scores it when the score screen asks."""

    def __init__(
        self,
        db: KaraokeDatabase,
        scores: ScoreManager,
        history: PlayHistoryManager,
        preferences: PreferenceManager,
        events: EventSystem,
        recorder: MicRecorder,
        get_now_playing: Callable[[], tuple[str | None, str | None, int]],
        get_song_length: Callable[[], int | None] = lambda: None,
        get_partner: Callable[[], str | None] = lambda: None,
        run_in_thread: Callable = run_in_worker_thread,
        run_in_background: Callable = gevent.spawn,
    ) -> None:
        """
        Args:
            get_now_playing: Returns (song file, singer, transpose in semitones)
                for the song on screen.
            get_song_length: Returns the playing song's length in seconds, or
                None if not known. (The recording can be longer: it keeps going
                while the song is paused.)
            get_partner: Returns who is singing the song with its singer on
                mic 2, or None for a solo.
            run_in_thread: Runs number crunching off the event loop. Tests
                replace it so everything runs in order.
            run_in_background: Starts a background task. Tests replace it too.
        """
        self._db = db
        self._scores = scores
        self._history = history
        self._preferences = preferences
        self._recorder = recorder
        self._get_now_playing = get_now_playing
        self._get_song_length = get_song_length
        self._get_partner = get_partner
        self._run_in_thread = run_in_thread
        self._run_in_background = run_in_background

        # Songs waiting for their key to be detected, one at a time.
        self._songs_needing_a_key: deque[str] = deque()
        self._detecting_keys = False

        events.on("playback_started", self._on_song_started)
        events.on("song_ended", self._on_song_ended)
        events.on("song_queued", self._on_song_queued)

    @property
    def enabled(self) -> bool:
        """Scoring is on in Settings, and this computer can record."""
        turned_on = bool(self._preferences.get_or_default("enable_scoring"))
        return turned_on and self._recorder.available()

    # -- Song lifecycle -----------------------------------------------------

    def _on_song_started(self) -> None:
        if not self.enabled:
            return
        device = self._preferences.get_or_default("scoring_device") or None
        self._recorder.start(device)

        song_file, _, _ = self._get_now_playing()
        if song_file:
            self._look_up_key_later(song_file)

    def _on_song_ended(self, _reason: str | None = None) -> None:
        # A recording still running here is one nobody asked to score. That
        # includes a transpose or restart: both replay the song from the top, so
        # what was sung so far was an abandoned attempt (maybe in the old key).
        # The replay starts a fresh recording when it begins.
        self._recorder.discard()

    def _on_song_queued(self, song_file: str) -> None:
        if self.enabled:
            self._look_up_key_later(song_file)

    def shutdown(self) -> None:
        """Stop and delete any recording, so pw-record doesn't keep running
        (and keep the mics open) after PiKaraoke exits."""
        self._recorder.discard()

    # -- Scoring ------------------------------------------------------------

    def finish(self) -> dict | None:
        """Stop recording the current song, score it, and save the score.

        Returns:
            The score to show on screen, or None when there is nothing to score
            (scoring is off, or the recording failed), so the screen can say so.
        """
        # Step 1: note whose performance this is, *before* anything that waits.
        # Stopping the recorder and scoring both wait, and while they do a skip
        # or the next song could change what is "now playing".
        play_id = self._history.current_play_id
        song_file, singer, transpose = self._get_now_playing()
        song_length = self._get_song_length()
        partner = self._get_partner()
        # The partner as a singer row, not a name: their name could be changed
        # (or merged into someone else's) while the scoring below waits.
        partner_id = self._history.singers.get_or_create(partner) if partner else None

        # Step 2: stop recording.
        recording = self._recorder.stop()
        if recording is None:
            return None

        # Step 3: score it, against the song's key if we know it.
        song_key = self._known_key_of(song_file)
        try:
            scores = self._run_in_thread(
                score_recording, (recording, song_key, transpose, partner is not None)
            )
        except _UNREADABLE_RECORDING as error:
            logging.error(f"Could not score the recording: {error}")
            return None
        finally:
            delete_recording(recording)
        score = scores.singer
        logging.info(
            f"Scored {singer} on {song_file}: {score.total} (key {song_key}, {transpose:+d})"
        )
        second_mic = scores.second_mic
        if second_mic:
            logging.info(f"Duet: {partner or 'the second mic'} scored {second_mic.total}")

        # Step 4: save the scores, and check each against the singer's
        # earlier best. Mic 2's is saved only when we know who held it.
        is_personal_best = False
        partner_is_personal_best = False
        if play_id is not None:
            self._scores.save(play_id, score)
            is_personal_best = self._beats_previous_best(singer, play_id, score.total)
            # Whoever the partner is now, after any rename or merge.
            current_partner = (
                self._history.singers.current_singer(partner_id) if partner_id else None
            )
            if current_partner and second_mic:
                partner = current_partner["name"]
                self._scores.save_duet_partner(play_id, current_partner["id"], second_mic)
                partner_is_personal_best = self._beats_previous_best(
                    partner, play_id, second_mic.total
                )

        # Step 5: what the score screen shows.
        for_the_screen = _parts_of(score, song_length)
        for_the_screen["singer"] = singer
        for_the_screen["personal_best"] = is_personal_best
        for_the_screen["second_mic"] = None
        for_the_screen["together"] = None
        if second_mic:
            for_the_screen["second_mic"] = _parts_of(second_mic, song_length)
            # The partner's name, or None when nobody was named for mic 2.
            for_the_screen["second_mic"]["singer"] = partner
            for_the_screen["second_mic"]["personal_best"] = partner_is_personal_best
            # A named duet also gets a team score.
            if partner:
                for_the_screen["together"] = together_score(score.total, second_mic.total)
        return for_the_screen

    def _beats_previous_best(self, singer: str | None, play_id: int, total: int | None) -> bool:
        """Whether this score beats everything the singer scored before it."""
        if not singer or total is None:
            return False
        previous_best = self._scores.get_personal_best(singer, exclude_play_id=play_id)
        return previous_best is not None and total > previous_best

    def _known_key_of(self, song_file: str | None) -> str | None:
        if not song_file:
            return None
        song_id = self._db.get_song_identity(song_file)[0]
        return self._scores.get_song_key(song_id) if song_id else None

    # -- Key detection, in the background -----------------------------------

    def _look_up_key_later(self, song_file: str) -> None:
        """Queue the song for key detection, unless its key is already known
        or it is already queued."""
        song_id = self._db.get_song_identity(song_file)[0]
        if song_id is None or self._scores.get_song_key(song_id) is not None:
            return
        if song_file in self._songs_needing_a_key:
            return
        self._songs_needing_a_key.append(song_file)

        if not self._detecting_keys:
            self._detecting_keys = True
            self._run_in_background(self._detect_queued_keys)

    def _detect_queued_keys(self) -> None:
        # One song at a time: on a Pi, decoding competes with the song playing.
        try:
            while self._songs_needing_a_key:
                self._detect_and_save_key(self._songs_needing_a_key.popleft())
        finally:
            self._detecting_keys = False

    def _detect_and_save_key(self, song_file: str) -> None:
        song_id = self._db.get_song_identity(song_file)[0]
        if song_id is None or self._scores.get_song_key(song_id) is not None:
            return  # deleted meanwhile, or detected already
        try:
            # Decoding runs ffmpeg as a separate program, which doesn't block the
            # event loop. Only the number crunching needs a worker thread.
            samples = _decode_song(song_file)
            key = self._run_in_thread(detect_key, (samples, KEY_SAMPLE_RATE))
        except _UNDECODABLE_SONG as error:
            logging.warning(f"Could not detect the key of {song_file}: {error}")
            return
        self._scores.set_song_key(song_id, key)
        logging.info(f"Detected key {key} for {song_file}")


def _decode_song(song_file: str) -> np.ndarray:
    """A song's audio as mono samples, for key detection.

    A zipped CDG song is a .zip holding a .cdg (the lyrics graphics) and an
    .mp3 (the music). ffmpeg can't open a zip, so the mp3 is read out of it and
    handed to ffmpeg directly.
    """
    if not song_file.casefold().endswith(".zip"):
        return decode_to_mono(song_file, KEY_SAMPLE_RATE)

    with zipfile.ZipFile(song_file) as archive:
        mp3_name = _played_mp3_in_zip(archive.namelist())
        mp3_bytes = archive.read(mp3_name)
    return decode_to_mono("pipe:0", KEY_SAMPLE_RATE, data=mp3_bytes)


def _played_mp3_in_zip(names_in_zip: list[str]) -> str:
    """The mp3 that playback plays from a zipped CDG song.

    Playback (FileResolver) only plays an mp3 that sits at the top of the zip
    next to a .cdg with the same name, like "Song.mp3" + "Song.cdg". So use the
    same rule here, or the key could come from a different track than the one
    the singer hears.

    Raises:
        ValueError: There is no such pair (playback can't play the song either),
            or there are several (it's unclear which one plays). The key is
            then left unknown, and the song is scored without it.
    """
    top_level = [name for name in names_in_zip if "/" not in name]
    cdg_names = {os.path.splitext(name)[0] for name in top_level if _has_extension(name, ".cdg")}
    playable_mp3s = [
        name
        for name in top_level
        if _has_extension(name, ".mp3") and os.path.splitext(name)[0] in cdg_names
    ]
    if len(playable_mp3s) != 1:
        raise ValueError(f"expected one .mp3 with a matching .cdg, found {len(playable_mp3s)}")
    return playable_mp3s[0]


def _has_extension(file_name: str, extension: str) -> bool:
    return os.path.splitext(file_name)[1].casefold() == extension


def _parts_of(score: PerformanceScore, song_length: int | None) -> dict:
    """One score's numbers, as the score screen reads them.

    Args:
        song_length: The song's length in seconds, if known. Otherwise the
            recording's length stands in for it.
    """
    was_judged = score.total is not None
    return {
        "total": score.total,
        "grade": score.grade,
        "in_key": score.in_key,
        "intonation": score.intonation,
        "participation": score.participation,
        # What was actually heard, in terms anyone can follow, so the screen
        # can show its working.
        "measured": {
            "seconds_sung": round(score.voiced_seconds),
            "song_seconds": song_length or round(score.recording_seconds),
            "notes_held": score.notes_held if was_judged else None,
            "notes_spot_on": score.notes_spot_on if was_judged else None,
            "percent_in_key": (
                round(100 * score.share_in_key) if score.share_in_key is not None else None
            ),
        },
    }
