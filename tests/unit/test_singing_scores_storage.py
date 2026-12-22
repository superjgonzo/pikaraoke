"""Unit tests for ScoreManager."""

import pytest

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.play_history_manager import PlayHistoryManager
from pikaraoke.lib.singer_manager import SingerManager
from pikaraoke.lib.singing_scores.judging import SCORER_VERSION, PerformanceScore
from pikaraoke.lib.singing_scores.storage import ScoreManager, together_score


@pytest.fixture
def db(tmp_path):
    d = KaraokeDatabase(str(tmp_path / "test.db"))
    yield d
    d.close()


@pytest.fixture
def events():
    return EventSystem()


@pytest.fixture
def singers(db, events):
    return SingerManager(db, events, lambda p: p)


@pytest.fixture
def history(db, events, singers):
    return PlayHistoryManager(db=db, events=events, singers=singers)


@pytest.fixture
def scores(db, history):
    # history first: it owns the plays table the scores reference.
    return ScoreManager(db)


@pytest.fixture
def song_id(db):
    db.insert_songs([{"file_path": "/songs/a.mp4", "youtube_id": "aaaaaaaaaaa", "format": "mp4"}])
    return db.get_song_identity("/songs/a.mp4")[0]


def result(total: int | None, channel: str = "left") -> PerformanceScore:
    return PerformanceScore(total, 80, 70, 90, 60.0, channel)


@pytest.fixture
def perform(history, events, scores, song_id):
    """Sing a song and score it; returns the play id."""

    def _perform(singer: str, total: int | None, reason: str = "complete") -> int:
        history.record_play(song_id, "aaaaaaaaaaa", singer, "Song A")
        play_id = history.db.query("SELECT MAX(id) AS id FROM plays")[0]["id"]
        scores.save(play_id, result(total))
        events.emit("song_ended", reason)
        return play_id

    return _perform


class TestStorage:
    def test_save_and_get(self, perform, scores):
        play_id = perform("Ana", 87)
        stored = scores.get(play_id)
        assert stored["total"] == 87
        assert stored["mic_channel"] == "left"
        assert stored["scorer_version"] == SCORER_VERSION

    def test_unscored_play_has_no_score(self, scores):
        assert scores.get(12345) is None

    def test_rescoring_replaces(self, perform, scores):
        play_id = perform("Ana", 50)
        scores.save(play_id, result(75))
        assert scores.get(play_id)["total"] == 75

    def test_deleting_a_play_deletes_its_score(self, perform, scores, history):
        play_id = perform("Ana", 87)
        history.delete_play(play_id)
        assert scores.get(play_id) is None

    def test_table_survives_reopening_the_database(self, tmp_path, events):
        path = str(tmp_path / "reopen.db")
        first = KaraokeDatabase(path)
        ScoreManager(first)
        first.close()
        again = KaraokeDatabase(path)
        ScoreManager(again)  # CREATE IF NOT EXISTS: no error on an existing table
        again.close()


class TestSongKey:
    def test_unknown_until_set(self, scores, song_id):
        assert scores.get_song_key(song_id) is None
        scores.set_song_key(song_id, "F#m")
        assert scores.get_song_key(song_id) == "F#m"


class TestLeaderboard:
    def test_ranks_by_top_five_average(self, perform, scores):
        for total in (90, 90, 90):
            perform("Ana", total)
        for total in (99, 60, 60):
            perform("Ben", total)
        board = scores.get_leaderboard()
        assert [row["singer"] for row in board] == ["Ana", "Ben"]
        assert board[0] == {"singer": "Ana", "top5_avg": 90.0, "best": 90, "songs": 3}
        assert board[1]["best"] == 99

    def test_only_the_five_best_count_toward_the_average(self, perform, scores):
        for total in (80, 80, 80, 80, 80, 10):
            perform("Ana", total)
        row = scores.get_leaderboard()[0]
        assert row["top5_avg"] == 80.0
        assert row["songs"] == 6

    def test_skipped_and_unjudged_songs_do_not_count(self, perform, scores):
        perform("Ana", 95, reason="skip")
        perform("Ana", None)
        assert scores.get_leaderboard() == []

    def test_min_songs_hides_one_hit_wonders(self, perform, scores):
        perform("Ana", 99)
        assert scores.get_leaderboard(min_songs=3) == []

    def test_session_filter(self, perform, scores, history):
        perform("Ana", 90)
        tonight = history.start_session("Tonight")
        perform("Ben", 70)
        assert [r["singer"] for r in scores.get_leaderboard(session_uuid=tonight)] == ["Ben"]

    def test_merged_singers_rank_as_one(self, perform, scores, singers):
        perform("Ana", 90)
        perform("Annie", 70)
        singers.merge("Annie", "Ana")
        assert scores.get_leaderboard() == [
            {"singer": "Ana", "top5_avg": 80.0, "best": 90, "songs": 2}
        ]


class TestPersonalBests:
    def test_personal_best_excludes_the_play_just_scored(self, perform, scores):
        perform("Ana", 80)
        latest = perform("Ana", 90)
        assert scores.get_personal_best("Ana") == 90
        assert scores.get_personal_best("ana", exclude_play_id=latest) == 80

    def test_no_personal_best_yet(self, scores):
        assert scores.get_personal_best("Nobody") is None


@pytest.fixture
def sing(db, history, events, scores, singers):
    """Sing any song (made on first use) and score it. With a partner, it's a
    duet: the partner sang mic 2 and scored partner_total."""

    def _sing(
        singer: str,
        song: str,
        total: int | None,
        reason: str = "complete",
        partner: str | None = None,
        partner_total: int | None = None,
    ) -> int:
        youtube_id = song.lower().replace(" ", "")[:11].ljust(11, "x")
        path = f"/songs/{song}.mp4"
        if db.get_song_identity(path)[0] is None:
            db.insert_songs([{"file_path": path, "youtube_id": youtube_id, "format": "mp4"}])
        history.record_play(db.get_song_identity(path)[0], youtube_id, singer, song)
        play_id = history.db.query("SELECT MAX(id) AS id FROM plays")[0]["id"]
        scores.save(play_id, result(total))
        if partner:
            partner_id = singers.get_or_create(partner)
            scores.save_duet_partner(play_id, partner_id, result(partner_total, "right"))
        events.emit("song_ended", reason)
        return play_id

    return _sing


class TestSongRecords:
    """Best by song: each song with the singers who scored highest on it."""

    def test_each_song_lists_its_best_singers(self, sing, scores):
        sing("Ana", "Jolene", 70)
        sing("Ben", "Jolene", 85)
        sing("Ana", "Toxic", 60)
        assert scores.get_song_records() == [
            {"song": "Toxic", "top": [{"singer": "Ana", "total": 60}]},
            {
                "song": "Jolene",
                "top": [{"singer": "Ben", "total": 85}, {"singer": "Ana", "total": 70}],
            },
        ]

    def test_a_singer_appears_once_per_song_with_their_best(self, sing, scores):
        for total in (50, 90, 70):
            sing("Ana", "Jolene", total)
        sing("Ben", "Jolene", 80)
        top = scores.get_song_records()[0]["top"]
        assert top == [{"singer": "Ana", "total": 90}, {"singer": "Ben", "total": 80}]

    def test_only_the_top_places_are_listed(self, sing, scores):
        for singer, total in (("Ana", 60), ("Ben", 70), ("Cy", 80), ("Di", 90)):
            sing(singer, "Jolene", total)
        top = scores.get_song_records(places=3)[0]["top"]
        assert [place["singer"] for place in top] == ["Di", "Cy", "Ben"]

    def test_a_tie_goes_to_whoever_sang_it_first(self, sing, scores):
        sing("Ana", "Jolene", 80)
        sing("Ben", "Jolene", 80)
        top = scores.get_song_records()[0]["top"]
        assert [place["singer"] for place in top] == ["Ana", "Ben"]

    def test_a_tie_goes_to_whoever_reached_the_score_first(self, sing, scores):
        # Ana sang it first, but Ben hit 90 before she caught up with him.
        sing("Ana", "Jolene", 50)
        sing("Ben", "Jolene", 90)
        sing("Ana", "Jolene", 90)
        top = scores.get_song_records()[0]["top"]
        assert [place["singer"] for place in top] == ["Ben", "Ana"]

    def test_every_scored_song_is_listed_so_search_can_find_it(self, sing, scores):
        for number in range(60):
            sing("Ana", f"Song {number}", 70)
        records = scores.get_song_records()
        assert len(records) == 60
        assert records[-1]["song"] == "Song 0"  # the oldest, still there

    def test_skipped_and_unjudged_songs_do_not_count(self, sing, scores):
        sing("Ana", "Jolene", 95, reason="skip")
        sing("Ben", "Jolene", None)
        assert scores.get_song_records() == []


class TestDuets:
    """A duet partner's score counts for them, and duets have their own records."""

    def test_the_partner_is_on_the_leaderboard(self, sing, scores):
        sing("Ana", "Jolene", 80, partner="Ben", partner_total=70)
        board = {row["singer"]: row["best"] for row in scores.get_leaderboard()}
        assert board == {"Ana": 80, "Ben": 70}

    def test_the_partner_is_on_the_songs_record(self, sing, scores):
        sing("Ana", "Jolene", 60, partner="Ben", partner_total=90)
        top = scores.get_song_records()[0]["top"]
        assert top == [{"singer": "Ben", "total": 90}, {"singer": "Ana", "total": 60}]

    def test_the_partner_has_a_personal_best(self, sing, scores):
        latest = sing("Ana", "Jolene", 60, partner="Ben", partner_total=90)
        assert scores.get_personal_best("Ben") == 90
        assert scores.get_personal_best("Ben", exclude_play_id=latest) is None

    def test_an_unjudged_partner_does_not_count(self, sing, scores):
        sing("Ana", "Jolene", 80, partner="Ben", partner_total=None)
        assert [row["singer"] for row in scores.get_leaderboard()] == ["Ana"]

    def test_together_score(self):
        assert together_score(80, 71) == 76  # 75.5 rounds up
        assert together_score(80, None) is None

    def test_duet_records_rank_pairs_by_their_together_score(self, sing, scores):
        sing("Ana", "Jolene", 80, partner="Ben", partner_total=70)  # together 75
        sing("Cy", "Jolene", 90, partner="Di", partner_total=90)  # together 90
        assert scores.get_duet_records() == [
            {
                "song": "Jolene",
                "top": [
                    {"singers": ["Cy", "Di"], "together": 90},
                    {"singers": ["Ana", "Ben"], "together": 75},
                ],
            }
        ]

    def test_a_pair_is_the_same_whichever_mic_they_held(self, sing, scores):
        sing("Ana", "Jolene", 60, partner="Ben", partner_total=60)
        sing("Ben", "Jolene", 80, partner="Ana", partner_total=80)
        top = scores.get_duet_records()[0]["top"]
        assert top == [{"singers": ["Ben", "Ana"], "together": 80}]

    def test_solos_and_skipped_duets_are_not_duet_records(self, sing, scores):
        sing("Ana", "Jolene", 80)
        sing("Ana", "Jolene", 80, reason="skip", partner="Ben", partner_total=80)
        assert scores.get_duet_records() == []

    def test_a_merge_moves_the_partners_duets(self, sing, scores, singers):
        play_id = sing("Ana", "Jolene", 80, partner="Bne", partner_total=70)
        scores.move_duets(singers.get_or_create("Bne"), singers.get_or_create("Ben"))
        assert scores.get_duet_partner(play_id)["singer"] == "Ben"

    def test_deleting_the_partner_deletes_their_duet_appearances(self, sing, scores, singers):
        play_id = sing("Ana", "Jolene", 80, partner="Ben", partner_total=70)
        singers.delete_singer("Ben")
        assert scores.get_duet_partner(play_id) is None
        assert scores.get(play_id)["total"] == 80  # Ana's own score stays
