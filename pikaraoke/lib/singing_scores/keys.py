"""Musical keys: naming them, which notes belong to them, and detecting a
song's key from its audio.

Keys are written the way they are stored in songs.musical_key: "A" for
A major, "F#m" for F sharp minor.

Notes are counted in "pitch classes": the 12 note names, ignoring which
octave, numbered from C = 0 up to B = 11.
"""

import numpy as np

from pikaraoke.lib.singing_scores.pitch import hz_to_midi

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Flats are accepted when reading a key, and stored as the same note's sharp.
_FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}

# Which notes a key contains, counted in semitones up from its first note.
_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)

# How strongly music in a key tends to use each of the 12 notes, counted up
# from the key's first note (Krumhansl & Kessler's listening experiments).
# The first note is used most, then the 5th, then the 3rd, and so on.
_MAJOR_KEY_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_KEY_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

# Key detection listens from a low bass note up to the top of most melodies.
_KEY_LOWEST_HZ = 60.0
_KEY_HIGHEST_HZ = 2000.0
# Audio is analysed in chunks of 4096 samples (about 0.25 s at 16 kHz).
_KEY_CHUNK_SAMPLES = 4096
_KEY_CHUNKS_PER_BATCH = 512

KEY_SAMPLE_RATE = 16000


def pitch_class(midi_note: float) -> int:
    """The note name a MIDI pitch is closest to, as a pitch class (C = 0)."""
    return int(round(midi_note)) % 12


def parse_key(key: str) -> tuple[int, bool]:
    """Read a key name: "F#m" -> (6, True), meaning F# (pitch class 6), minor."""
    is_minor = key.endswith("m")
    note_name = key[:-1] if is_minor else key
    note_name = _FLAT_TO_SHARP.get(note_name, note_name)
    if note_name not in NOTE_NAMES:
        raise ValueError(f"Unrecognised key: {key!r}")
    return NOTE_NAMES.index(note_name), is_minor


def notes_in_key(key: str, transpose: int = 0) -> set[int]:
    """The pitch classes that belong to a key, after transposing it.

    Args:
        key: The song's key, such as "A" or "F#m".
        transpose: Semitones the song was shifted by when it played. A song in
            C transposed up 2 is sung in D.
    """
    first_note, is_minor = parse_key(key)
    scale = _MINOR_SCALE if is_minor else _MAJOR_SCALE
    return {(first_note + transpose + step) % 12 for step in scale}


def transposed_key(key: str, transpose: int) -> str:
    """The key a song is in after transposing it: ("C", 2) -> "D",
    ("Am", -1) -> "G#m"."""
    first_note, is_minor = parse_key(key)
    name = NOTE_NAMES[(first_note + transpose) % 12]
    return name + "m" if is_minor else name


def detect_key(samples: np.ndarray, sample_rate: int) -> str:
    """Work out which key a song is in, from its audio.

    Adds up how much of each of the 12 notes is heard across the whole song,
    then picks the key whose typical note usage looks most like that.
    """
    note_usage = _how_much_of_each_note(samples, sample_rate)
    # With every note heard equally (silence, or no music in range) there is
    # nothing to compare against: every key would match equally badly, and the
    # answer would just be whichever key was checked first. Say so instead, so
    # no wrong key is saved for the song.
    if np.ptp(note_usage) == 0:
        raise ValueError("No music to detect a key from")
    return _closest_key(note_usage)


def _how_much_of_each_note(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """How strongly each of the 12 notes is heard across the song.

    Splits the song into chunks, finds the frequencies in each chunk, and adds
    each frequency's loudness to the note it belongs to (in any octave).
    """
    if samples.size < _KEY_CHUNK_SAMPLES:
        raise ValueError("Too little audio to detect a key")

    # Half-overlapping chunks, each tapered at the edges so they blend smoothly.
    chunks = np.lib.stride_tricks.sliding_window_view(samples, _KEY_CHUNK_SAMPLES)
    chunks = chunks[:: _KEY_CHUNK_SAMPLES // 2]
    taper = np.hanning(_KEY_CHUNK_SAMPLES)

    # Which note each frequency in a chunk's spectrum belongs to.
    frequencies = np.fft.rfftfreq(_KEY_CHUNK_SAMPLES, 1 / sample_rate)
    in_range = (frequencies >= _KEY_LOWEST_HZ) & (frequencies <= _KEY_HIGHEST_HZ)
    note_of_frequency = np.round(hz_to_midi(frequencies[in_range])).astype(int) % 12

    # Loudness of each frequency, added up over the whole song.
    loudness = np.zeros(in_range.sum())
    for start in range(0, len(chunks), _KEY_CHUNKS_PER_BATCH):
        batch = chunks[start : start + _KEY_CHUNKS_PER_BATCH] * taper
        spectrum = np.abs(np.fft.rfft(batch, axis=1))
        loudness += spectrum[:, in_range].sum(axis=0)

    return np.bincount(note_of_frequency, weights=loudness, minlength=12)


def _closest_key(note_usage: np.ndarray) -> str:
    """The key (of all 24 major and minor keys) whose typical note usage best
    matches the song's, measured by correlation."""
    best_key, best_match = "C", -2.0
    for first_note in range(12):
        for profile, suffix in ((_MAJOR_KEY_PROFILE, ""), (_MINOR_KEY_PROFILE, "m")):
            # Shift the profile so it starts on this key's first note.
            profile_for_this_key = np.roll(profile, first_note)
            match = float(np.corrcoef(note_usage, profile_for_this_key)[0, 1])
            if match > best_match:
                best_key, best_match = NOTE_NAMES[first_note] + suffix, match
    return best_key
