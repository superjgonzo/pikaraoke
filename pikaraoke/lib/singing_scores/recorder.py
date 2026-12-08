"""Recording the singers' microphones while a song plays.

Uses PipeWire's `pw-record` command, the same audio system that already plays
the mics through the speakers on a Raspberry Pi. Running it as a separate
program means a slow disk or a stuck recorder can never freeze PiKaraoke.
"""

import glob
import logging
import os
import shutil
import signal
import subprocess
import tempfile
from typing import Callable

# 16,000 samples a second captures everything a voice does, with a third of the
# data of CD-quality 48,000.
_SAMPLE_RATE = 16000
# Two channels: with the mixer sending mic 1 to the left and mic 2 to the
# right, the scorer can tell which mic was actually sung into.
_CHANNELS = 2
# How long to wait for pw-record to finish writing before forcing it to quit.
_STOP_TIMEOUT_SECONDS = 5
# The ways launching pw-record is known to fail. OSError: the program is
# missing or cannot be run. TypeError: the launcher itself is broken, which is
# what crashed PiKaraoke on the Pi (see start()).
_COULD_NOT_LAUNCH = (OSError, TypeError)


class MicRecorder:
    """Records one song's performance at a time, to a WAV file.

    Usage: start() when the song starts, then either stop() to keep the
    recording for scoring, or discard() to throw it away.
    """

    def __init__(self, recordings_folder: str, start_process: Callable | None = None) -> None:
        """
        Args:
            recordings_folder: Where recordings are written while a song plays.
            start_process: Launches pw-record. Tests replace it with a fake.
                Left as None, start() uses subprocess.Popen.
        """
        self._folder = recordings_folder
        self._start_process = start_process
        self._process: subprocess.Popen | None = None
        self._recording_path: str | None = None

        os.makedirs(recordings_folder, exist_ok=True)
        # Any recording still here was left by a crash mid-song. Nothing will
        # ever score it, so it is only taking up space.
        for leftover in glob.glob(os.path.join(recordings_folder, "*.wav")):
            delete_recording(leftover)

    @staticmethod
    def available() -> bool:
        """Whether this computer can record (pw-record is installed)."""
        return shutil.which("pw-record") is not None

    @property
    def is_recording(self) -> bool:
        return self._process is not None

    def start(self, device: str | None) -> bool:
        """Start recording, unless a recording is already running.

        Args:
            device: The PipeWire input to record, or None for the default one.

        Returns:
            True if a recording is running afterwards.
        """
        if self.is_recording:
            return True

        path = self._new_recording_file()
        command = [
            "pw-record",
            "--rate", str(_SAMPLE_RATE),
            "--channels", str(_CHANNELS),
            "--format", "s16",  # 16-bit samples
        ]  # fmt: skip
        if device:
            command += ["--target", device]
        command.append(path)

        # subprocess.Popen is looked up here, at the moment of use, and not kept
        # from when this file was loaded. PiKaraoke's networking library
        # (gevent) swaps in its own Popen at startup, and the original one it
        # replaces no longer works afterwards.
        start_process = self._start_process or subprocess.Popen

        # A song must still play when the recording cannot start; it just goes
        # unscored.
        try:
            self._process = start_process(
                command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        except _COULD_NOT_LAUNCH as error:
            logging.error(f"Could not start the microphone recording: {error}")
            delete_recording(path)
            return False

        self._recording_path = path
        logging.debug(f"Recording the microphones to {path}")
        return True

    def stop(self) -> str | None:
        """Stop recording and return the finished WAV file's path.

        Returns None if nothing was recording, or if pw-record had already quit
        on its own (a recording cut short like that is not worth scoring).
        """
        process, path = self._process, self._recording_path
        self._process = None
        self._recording_path = None
        if process is None or path is None:
            return None

        already_quit = process.poll() is not None
        if already_quit:
            logging.error(f"pw-record quit early, with exit code {process.returncode}")
            delete_recording(path)
            return None

        # Ctrl+C (SIGINT) rather than a plain kill: on Ctrl+C, pw-record finishes
        # writing the WAV file properly before it exits.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            logging.warning("pw-record did not stop when asked; forcing it to quit")
            process.kill()
            process.wait()
        return path

    def discard(self) -> None:
        """Stop recording and delete the recording, unscored."""
        path = self.stop()
        if path:
            delete_recording(path)

    def _new_recording_file(self) -> str:
        """Create an empty, uniquely named WAV file for pw-record to fill."""
        file_handle, path = tempfile.mkstemp(suffix=".wav", dir=self._folder)
        os.close(file_handle)
        return path


def delete_recording(path: str) -> None:
    """Delete a recording. One that is already gone is fine."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as error:
        logging.warning(f"Could not delete the recording {path}: {error}")
