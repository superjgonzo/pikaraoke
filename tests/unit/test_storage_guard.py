"""Tests for StorageGuard: which songs it removes to free space, and which it never does."""

import os

import pytest

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.preference_manager import PreferenceManager
from pikaraoke.lib.song_manager import SongManager
from pikaraoke.lib.storage_guard import BYTES_PER_GB, StorageGuard

# In these tests every song "takes up" this much space when it is deleted.
SONG_SIZE = BYTES_PER_GB // 2


class Library:
    """A songs folder with a database, and a pretend disk that gains
    SONG_SIZE of free space each time a song file is deleted."""

    def __init__(self, tmp_path, free_gb_at_start: float) -> None:
        self.folder = str(tmp_path / "songs")
        os.makedirs(self.folder)
        self.db = KaraokeDatabase(str(tmp_path / "test.db"))
        self.song_manager = SongManager(
            self.folder, db=self.db, events=EventSystem(), get_title_tidy=lambda: False
        )
        self.preferences = PreferenceManager(config_file_path=str(tmp_path / "config.ini"))
        self.in_use: set[str] = set()
        # Songs stored on a second drive mounted inside the songs folder.
        self.on_other_disk: set[str] = set()
        self.folder_is_readable = True
        self._free_at_start = int(free_gb_at_start * BYTES_PER_GB)
        self._songs_added = 0
        self.db.execute("INSERT INTO sessions (uuid) VALUES ('session')")
        self.db.execute("INSERT INTO singers (name) VALUES ('Maya')")
        self.guard = StorageGuard(
            db=self.db,
            song_manager=self.song_manager,
            preferences=self.preferences,
            songs_folder=self.folder,
            is_song_in_use=lambda path: path in self.in_use,
            measure_free_bytes=self._free_bytes,
            find_disk_of=lambda path: 2 if path in self.on_other_disk else 1,
        )

    def _free_bytes(self, _folder: str) -> int:
        if not self.folder_is_readable:
            raise FileNotFoundError(self.folder)
        songs_deleted = self._songs_added - len(os.listdir(self.folder))
        return self._free_at_start + songs_deleted * SONG_SIZE

    def add_song(
        self,
        name: str,
        youtube_id: str | None = "auto",
        days_old: int = 30,
        plays: int = 0,
        last_played_days_ago: int = 1,
        starred: bool = False,
        downloaded_by_pikaraoke: bool = True,
    ) -> str:
        """Add a song file and its database row. Returns the file's path."""
        if youtube_id == "auto":
            youtube_id = f"{name:_<11}"[:11]
        suffix = f"---{youtube_id}" if youtube_id else ""
        path = os.path.join(self.folder, f"{name}{suffix}.mp4")
        with open(path, "wb"):
            pass
        self._songs_added += 1
        self.song_manager.songs.add(path)
        self.db.insert_songs([{"file_path": path, "youtube_id": youtube_id, "format": "mp4"}])
        self.db.execute(
            "UPDATE songs SET created_at = datetime('now', ?) WHERE file_path = ?",
            (f"-{days_old} days", path),
        )
        if downloaded_by_pikaraoke:
            self.guard.remember_download(path)
        for _ in range(plays):
            self.db.execute(
                "INSERT INTO plays (session_id, youtube_id, song_title, performer, played_at) "
                "VALUES (1, ?, ?, 'Maya', datetime('now', ?))",
                (youtube_id, name, f"-{last_played_days_ago} days"),
            )
        if starred:
            self.db.execute(
                "INSERT INTO singer_songs (singer_id, youtube_id, song_title, starred) "
                "VALUES (1, ?, ?, 1)",
                (youtube_id, name),
            )
        return path

    def delete_by_hand(self, path: str) -> None:
        """The host deletes a song from the Songs page. The disk is still as
        short of space afterwards as the test set it up to be."""
        self.song_manager.delete(path)
        self._songs_added -= 1

    def songs_left(self) -> set[str]:
        return {name.split("---")[0].removesuffix(".mp4") for name in os.listdir(self.folder)}


@pytest.fixture
def low_on_space(tmp_path) -> Library:
    """A library half a gigabyte short: removing one song is enough."""
    return Library(tmp_path, free_gb_at_start=0.5)


class TestWhenThereIsRoom:
    def test_nothing_is_removed(self, tmp_path):
        library = Library(tmp_path, free_gb_at_start=5)
        library.add_song("Never sung")

        assert library.guard.make_room() is True
        assert library.songs_left() == {"Never sung"}
        assert library.guard.is_low() is False


class TestWhichSongGoesFirst:
    def test_the_least_sung_song(self, low_on_space):
        low_on_space.add_song("Crowd favourite", plays=9)
        low_on_space.add_song("Sung once", plays=1)
        low_on_space.add_song("Sung twice", plays=2)

        assert low_on_space.guard.make_room() is True
        assert low_on_space.songs_left() == {"Crowd favourite", "Sung twice"}

    def test_among_equals_the_one_sung_longest_ago(self, low_on_space):
        low_on_space.add_song("Sung last week", plays=2, last_played_days_ago=7)
        low_on_space.add_song("Sung last year", plays=2, last_played_days_ago=365)

        low_on_space.guard.make_room()
        assert low_on_space.songs_left() == {"Sung last week"}

    def test_only_as_many_as_needed(self, tmp_path):
        """One gigabyte short, at half a gigabyte a song: two go, the rest stay."""
        library = Library(tmp_path, free_gb_at_start=0)
        for plays, name in enumerate(["A", "B", "C", "D"]):
            library.add_song(name, plays=plays)

        assert library.guard.make_room() is True
        assert library.songs_left() == {"C", "D"}


class TestWhatIsNeverRemoved:
    def test_files_copied_in_by_hand(self, low_on_space):
        """No YouTube id means it could not be downloaded again."""
        low_on_space.add_song("My own recording", youtube_id=None, downloaded_by_pikaraoke=False)

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"My own recording"}

    def test_files_copied_in_that_are_named_like_a_download(self, low_on_space):
        """A YouTube id in the file name is not proof PiKaraoke downloaded it,
        or that YouTube still has it."""
        low_on_space.add_song("Rare live bootleg", downloaded_by_pikaraoke=False)

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Rare live bootleg"}

    def test_a_file_copied_in_after_its_download_was_deleted(self, low_on_space):
        """Same YouTube id as an earlier download, but a different file: the
        list of downloads is per file, so this one is not on it."""
        downloaded = low_on_space.add_song("Live version", youtube_id="abcdefghijk")
        low_on_space.delete_by_hand(downloaded)
        low_on_space.add_song(
            "Live version", youtube_id="abcdefghijk", downloaded_by_pikaraoke=False
        )

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Live version"}

    def test_a_file_swapped_in_under_a_downloads_name(self, low_on_space):
        """Replaced on disk without PiKaraoke noticing: the size gives it away."""
        path = low_on_space.add_song("Replaced by hand")
        with open(path, "wb") as swapped_in:
            swapped_in.write(b"a different recording")

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Replaced by hand"}

    def test_a_download_is_still_removable_after_being_renamed(self, low_on_space):
        """The other direction: renaming must not make a download permanent."""
        path = low_on_space.add_song("Old name")
        low_on_space.song_manager.rename(path, "New name---Old name___")

        assert low_on_space.guard.make_room() is True
        assert low_on_space.songs_left() == set()

    def test_songs_on_another_disk(self, low_on_space):
        """Deleting them would not free any space on the disk that is full."""
        on_usb = low_on_space.add_song("On the USB drive")
        low_on_space.on_other_disk.add(on_usb)

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"On the USB drive"}

    def test_starred_favourites(self, low_on_space):
        low_on_space.add_song("Maya's favourite", starred=True)

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Maya's favourite"}

    def test_songs_playing_or_queued(self, low_on_space):
        queued = low_on_space.add_song("Up next")
        low_on_space.in_use.add(queued)

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Up next"}

    def test_songs_downloaded_in_the_last_few_days(self, low_on_space):
        """Unsung only because nobody has had the chance yet."""
        low_on_space.add_song("Downloaded tonight", days_old=0)

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Downloaded tonight"}

    def test_anything_when_switched_off_in_settings(self, low_on_space):
        low_on_space.preferences.set("auto_free_space", False)
        low_on_space.add_song("Never sung")

        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Never sung"}


class TestAfterRemoving:
    def test_the_song_leaves_the_library_but_its_plays_are_kept(self, low_on_space):
        path = low_on_space.add_song("Sung once", plays=1)

        low_on_space.guard.make_room()

        assert path not in low_on_space.song_manager.songs
        assert low_on_space.db.get_song_identity(path)[0] is None
        assert low_on_space.db.query("SELECT COUNT(*) AS n FROM plays")[0]["n"] == 1


class TestWhenTheSongsFolderIsUnavailable:
    """An unplugged drive, for example."""

    def test_nothing_is_removed_and_the_download_does_not_go_ahead(self, low_on_space):
        low_on_space.add_song("Never sung")
        low_on_space.folder_is_readable = False

        assert low_on_space.guard.free_bytes() is None
        assert low_on_space.guard.is_low() is False
        assert low_on_space.guard.make_room() is False
        assert low_on_space.songs_left() == {"Never sung"}
