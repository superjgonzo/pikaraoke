"""Records the singers' microphones for the song on screen."""

import glob
import logging
import os
import shutil
import signal
import subprocess
import tempfile
from typing import Callable

# 16 kHz covers the whole vocal range with a third of 48 kHz's data. Two channels:
# a mixer sending one mic per side lets the scorer pick the mic actually sung into.
_RATE = 16000
_CHANNELS = 2
_STOP_TIMEOUT_S = 5


class VocalCapture:
    """One pw-record process per performance, writing a WAV for the scorer.

    PipeWire's recorder rather than PortAudio: the mic passthrough already works
    through PipeWire on Linux, and a subprocess cannot stall the gevent loop.
    """

    def __init__(self, recordings_dir: str, popen: Callable = subprocess.Popen) -> None:
        self._dir = recordings_dir
        self._popen = popen
        self._process: subprocess.Popen | None = None
        self._path: str | None = None
        os.makedirs(recordings_dir, exist_ok=True)
        # Left behind by a crash mid-song; nothing will ever score them.
        for stale in glob.glob(os.path.join(recordings_dir, "*.wav")):
            remove_recording(stale)

    @staticmethod
    def available() -> bool:
        return shutil.which("pw-record") is not None

    @property
    def is_recording(self) -> bool:
        return self._process is not None

    def start(self, device: str | None) -> bool:
        """Start recording, unless already recording this performance.

        A transpose or restart replays the stream but continues the performance,
        so a second start keeps the recording that is running.

        Args:
            device: PipeWire source name; None records the default source.
        """
        if self._process is not None:
            return True
        fd, path = tempfile.mkstemp(suffix=".wav", dir=self._dir)
        os.close(fd)
        cmd = ["pw-record", "--rate", str(_RATE), "--channels", str(_CHANNELS), "--format", "s16"]
        if device:
            cmd += ["--target", device]
        cmd.append(path)
        try:
            self._process = self._popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            logging.error(f"Could not start the vocal recording: {e}")
            remove_recording(path)
            return False
        self._path = path
        logging.debug(f"Recording vocals to {path}")
        return True

    def stop(self) -> str | None:
        """Stop recording and return the finished WAV, or None if there is none."""
        process, path = self._process, self._path
        self._process = self._path = None
        if process is None or path is None:
            return None
        if process.poll() is not None:
            logging.error(f"pw-record exited early with code {process.returncode}")
            remove_recording(path)
            return None
        # SIGINT, not SIGTERM: pw-record finalises the WAV header on interrupt.
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=_STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            logging.warning("pw-record did not stop; killing it")
            process.kill()
            process.wait()
        return path

    def discard(self) -> None:
        """Stop recording and delete it: the song ended without being scored."""
        path = self.stop()
        if path:
            remove_recording(path)


def remove_recording(path: str) -> None:
    """Delete a recording; one already gone is fine."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError as e:
        logging.warning(f"Could not delete recording {path}: {e}")
