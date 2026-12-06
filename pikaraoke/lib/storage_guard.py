"""Keeps the songs folder from filling its disk.

A full disk breaks more than downloads: the same disk usually holds the
database and the temporary files written while a song plays. So before each
download, the guard checks that a safety margin of space is free. If it isn't,
the guard deletes the least-sung songs until it is.

What the guard may delete is deliberately narrow. A song is only removed if:

  - PiKaraoke downloaded it from YouTube itself, so it can be downloaded
    again. Files copied in by hand are never touched, even ones named like
    a YouTube download: the guard keeps its own list of confirmed downloads.
    (Songs downloaded before this list existed are left alone too.)
  - it is on the same disk as the songs folder, so removing it frees the
    space being measured (a second drive can be mounted inside the folder),
  - it isn't playing or waiting in the queue,
  - nobody has starred it as a favourite,
  - and it has been in the library for a few days (a song downloaded tonight
    has no plays only because nobody has sung it yet).

Play history is kept when a song is removed, so its place in the rankings
survives if it is downloaded again later.
"""

import logging
import os
import shutil
from typing import Callable

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.preference_manager import PreferenceManager
from pikaraoke.lib.song_manager import SongManager

BYTES_PER_GB = 1024**3

# Downloads only start while at least this much space is free.
MIN_FREE_BYTES = 1 * BYTES_PER_GB
# Songs newer than this are never removed.
_KEEP_NEW_SONGS_FOR_DAYS = 3

# The guard's own list of songs PiKaraoke downloaded, by YouTube id. A YouTube
# id in a file name is not proof: anyone can copy in a file named that way.
#
# Created here, not in KaraokeDatabase with the other tables: upstream numbers
# its database versions, and this fork must not claim one of those numbers.
_CREATE_DOWNLOADS_TABLE = """
CREATE TABLE IF NOT EXISTS downloaded_songs (
    youtube_id TEXT PRIMARY KEY,
    downloaded_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

# Confirmed downloads that are old enough and that nobody has starred, with the
# least-sung first. Among songs sung equally often, the one sung longest ago
# goes first (and a song never sung at all sorts before any that has been).
#
# Plays and favourites are matched by YouTube id, not song row, so that a
# song's history still counts after it was deleted and downloaded again.
_REMOVAL_CANDIDATES = f"""
SELECT song.file_path
FROM songs AS song
JOIN downloaded_songs AS download ON download.youtube_id = song.youtube_id
LEFT JOIN plays AS play ON play.youtube_id = song.youtube_id
WHERE song.created_at < datetime('now', '-{_KEEP_NEW_SONGS_FOR_DAYS} days')
  AND NOT EXISTS (
      SELECT 1
      FROM singer_songs AS favourite
      WHERE favourite.starred = 1
        AND favourite.youtube_id = song.youtube_id
  )
GROUP BY song.id
ORDER BY COUNT(play.id), MAX(play.played_at), song.created_at
"""


def free_bytes_in(folder: str) -> int:
    """How much space is free on the disk that holds this folder."""
    return shutil.disk_usage(folder).free


def disk_of(path: str) -> int:
    """A number identifying the disk a file or folder is stored on."""
    return os.stat(path).st_dev


class StorageGuard:
    """Checks free space in the songs folder, and frees some when it runs low."""

    def __init__(
        self,
        db: KaraokeDatabase,
        song_manager: SongManager,
        preferences: PreferenceManager,
        events: EventSystem,
        songs_folder: str,
        is_song_in_use: Callable[[str], bool],
        measure_free_bytes: Callable[[str], int] = free_bytes_in,
        find_disk_of: Callable[[str], int] = disk_of,
    ) -> None:
        """
        Args:
            songs_folder: The folder downloads are saved to.
            is_song_in_use: Whether a song is playing or queued right now.
            measure_free_bytes: Reads a folder's free space. Tests replace it.
            find_disk_of: Says which disk a path is on. Tests replace it.
        """
        self._db = db
        self._song_manager = song_manager
        self._preferences = preferences
        self._songs_folder = songs_folder
        self._is_song_in_use = is_song_in_use
        self._measure_free_bytes = measure_free_bytes
        self._find_disk_of = find_disk_of

        self._db.execute(_CREATE_DOWNLOADS_TABLE)
        events.on("song_downloaded", self._remember_download)

    def _remember_download(self, _song_path: str, youtube_id: str | None) -> None:
        """Note that PiKaraoke downloaded this song itself."""
        if youtube_id:
            self._db.execute(
                "INSERT OR REPLACE INTO downloaded_songs (youtube_id) VALUES (?)", (youtube_id,)
            )

    def free_bytes(self) -> int | None:
        """Free space on the songs folder's disk, or None if the folder can't
        be read right now (a USB drive that was unplugged, for example)."""
        try:
            return self._measure_free_bytes(self._songs_folder)
        except OSError as error:
            logging.warning(f"Could not read the songs folder's free space: {error}")
            return None

    def is_low(self) -> bool:
        """Whether free space is known to be under the safety margin."""
        free = self.free_bytes()
        return free is not None and free < MIN_FREE_BYTES

    def make_room(self) -> bool:
        """Make sure there is room for a download, removing songs if needed.

        Returns:
            True if there is enough free space now. False if there isn't and
            nothing more can safely be removed (or removing is switched off),
            or if the songs folder can't be read at all.
        """
        if self.free_bytes() is None:
            return False
        if not self.is_low():
            return True
        if not self._preferences.get_or_default("auto_free_space"):
            logging.warning("Storage is low, and automatic clean-up is switched off")
            return False

        for song_path in self._songs_safe_to_remove():
            self._remove(song_path)
            if not self.is_low():
                return True

        logging.warning("Storage is low, and no more songs can safely be removed")
        return False

    def _songs_safe_to_remove(self) -> list[str]:
        """Songs the guard may delete, in the order it should delete them."""
        candidates = [row["file_path"] for row in self._db.query(_REMOVAL_CANDIDATES)]
        return [
            path
            for path in candidates
            if self._is_on_songs_disk(path) and not self._is_song_in_use(path)
        ]

    def _is_on_songs_disk(self, song_path: str) -> bool:
        """Whether removing this song frees space on the disk being measured.

        Another drive can be mounted in a subfolder of the songs folder. Songs
        on it are part of the library, but deleting them would not help.
        """
        try:
            return self._find_disk_of(song_path) == self._find_disk_of(self._songs_folder)
        except OSError:
            return False

    def _remove(self, song_path: str) -> None:
        name = self._song_manager.display_name_from_path(song_path)
        try:
            self._song_manager.delete(song_path)
        except OSError as error:
            logging.error(f"Could not remove {name} to free up space: {error}")
            return
        logging.info(f"Removed the little-sung song {name} to free up space")
