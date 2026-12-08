"""Reading audio: microphone recordings, and the audio of song files."""

import subprocess
import wave

import numpy as np

# 16-bit samples run from -32768 to 32767; dividing by this gives -1.0 to 1.0.
_INT16_FULL_SCALE = 32768.0


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a 16-bit WAV recording.

    Returns:
        (samples, sample_rate), where samples has one row per channel (so a
        stereo file gives two rows: left, then right), scaled to -1.0..1.0.
    """
    with wave.open(path, "rb") as wav:
        bytes_per_sample = wav.getsampwidth()
        if bytes_per_sample != 2:
            raise ValueError(f"{path}: expected 16-bit audio, got {8 * bytes_per_sample}-bit")
        channel_count = wav.getnchannels()
        sample_rate = wav.getframerate()
        raw_bytes = wav.readframes(wav.getnframes())

    # WAV stores channels interleaved: L, R, L, R, ...
    interleaved = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / _INT16_FULL_SCALE
    one_row_per_channel = interleaved.reshape(-1, channel_count).T
    return one_row_per_channel, sample_rate


def decode_to_mono(path: str, sample_rate: int, data: bytes | None = None) -> np.ndarray:
    """Decode a song file's audio to mono samples (-1.0..1.0) using ffmpeg.

    Args:
        path: The media file to decode, or "pipe:0" to decode `data` instead.
        sample_rate: The sample rate to convert to.
        data: Encoded audio to hand ffmpeg directly, for audio that is not a file
            on disk (such as the mp3 inside a zipped CDG song).
    """
    command = [
        "ffmpeg",
        "-v", "error",                # only print real problems
        "-i", path,                   # input file (or the data on stdin)
        "-vn",                        # ignore any video
        "-ac", "1",                   # mix down to one channel
        "-ar", str(sample_rate),      # resample
        "-f", "f32le",                # output raw 32-bit float samples...
        "-",                          # ...to stdout
    ]  # fmt: skip
    result = subprocess.run(command, input=data, capture_output=True, check=True)
    return np.frombuffer(result.stdout, dtype="<f4")
