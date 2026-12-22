"""Saving singing scores, remembering each song's key, and the leaderboards.

Scores live in their own table, performance_scores, with one row per
performance (a "play" in PiKaraoke's play history).
"""

from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.singing_scores.judging import SCORER_VERSION, PerformanceScore

# Why this table is created here, and not in KaraokeDatabase with the rest:
# upstream PiKaraoke numbers its database versions, and this fork must never
# claim a version number upstream might later use. "CREATE TABLE IF NOT
# EXISTS" needs no version number at all.
#
# Why there is no singer column: the singer belongs to the play. So merging two
# singers (which moves their plays) brings their scores along automatically,
# and deleting a play deletes its score too (ON DELETE CASCADE).
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS performance_scores (
    play_id INTEGER PRIMARY KEY REFERENCES plays(id) ON DELETE CASCADE,
    -- NULL when there was too little singing to judge.
    total INTEGER,
    -- NULL when the song's key wasn't known yet.
    in_key INTEGER,
    intonation INTEGER,
    participation INTEGER NOT NULL,
    voiced_seconds REAL NOT NULL,
    mic_channel TEXT NOT NULL,
    -- Which version of the scoring rules produced this row.
    scorer_version INTEGER NOT NULL,
    scored_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

# A score counts on the leaderboards only if the performance got a score and
# the song was sung to the end. Skipped songs stay off the board.
_COUNTS_ON_LEADERBOARD = "score.total IS NOT NULL AND play.completed = 1"

# The leaderboard ranks singers by the average of their best few scores.
_BEST_SCORES_AVERAGED = 5


class ScoreManager:
    """Saves performance scores and ranks singers by them."""

    def __init__(self, db: KaraokeDatabase) -> None:
        self.db = db
        self.db.execute(_CREATE_TABLE)

    # -- Scores -------------------------------------------------------------

    def save(self, play_id: int, score: PerformanceScore) -> None:
        """Save a performance's score, replacing any earlier one for it."""
        self.db.execute(
            """
            INSERT OR REPLACE INTO performance_scores (
                play_id, total, in_key, intonation, participation,
                voiced_seconds, mic_channel, scorer_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                play_id,
                score.total,
                score.in_key,
                score.intonation,
                score.participation,
                score.voiced_seconds,
                score.channel,
                SCORER_VERSION,
            ),
        )

    def get(self, play_id: int) -> dict | None:
        """A performance's saved score, or None if it was never scored."""
        rows = self.db.query("SELECT * FROM performance_scores WHERE play_id = ?", (play_id,))
        return dict(rows[0]) if rows else None

    # -- Song keys ----------------------------------------------------------

    def get_song_key(self, song_id: int) -> str | None:
        """The song's key ("A", "F#m"), or None until it has been detected."""
        rows = self.db.query("SELECT musical_key FROM songs WHERE id = ?", (song_id,))
        return rows[0]["musical_key"] if rows else None

    def set_song_key(self, song_id: int, key: str) -> None:
        self.db.execute(
            "UPDATE songs SET musical_key = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (key, song_id),
        )

    # -- Leaderboards -------------------------------------------------------

    def get_leaderboard(
        self, session_uuid: str | None = None, min_songs: int = 1, limit: int = 20
    ) -> list[dict]:
        """Singers ranked by the average of their 5 best scores.

        Averaging the best five rewards someone who sings well across several
        songs over one lucky performance, without punishing them for a song they
        tried just for fun. Their single best score is shown alongside.

        Args:
            session_uuid: Rank only one session ("tonight"), not all time.
            min_songs: Scored songs a singer needs to appear at all, so one fluke
                can't top the all-time board.
            limit: How many singers to return.

        Returns:
            Rows of {singer, top5_avg, best, songs}, best first.
        """
        only_this_session = ""
        session_params: tuple = ()
        if session_uuid:
            only_this_session = "AND play.session_id = (SELECT id FROM sessions WHERE uuid = ?)"
            session_params = (session_uuid,)

        rows = self.db.query(
            f"""
            -- Step 1: every score that counts, numbered per singer from their
            -- best (1) downwards.
            WITH ranked_scores AS (
                SELECT
                    play.singer_id,
                    score.total,
                    ROW_NUMBER() OVER (
                        PARTITION BY play.singer_id
                        ORDER BY score.total DESC
                    ) AS place_among_own_scores
                FROM performance_scores AS score
                JOIN plays AS play ON play.id = score.play_id
                WHERE {_COUNTS_ON_LEADERBOARD} {only_this_session}
            )

            -- Step 2: one row per singer.
            SELECT
                singer.name AS singer,
                ROUND(AVG(
                    CASE WHEN place_among_own_scores <= {_BEST_SCORES_AVERAGED}
                    THEN total END
                ), 1) AS top5_avg,
                MAX(total) AS best,
                COUNT(*) AS songs
            FROM ranked_scores
            JOIN singers AS singer ON singer.id = ranked_scores.singer_id
            GROUP BY ranked_scores.singer_id
            HAVING COUNT(*) >= ?

            -- Ties go to the higher single best, then to whoever sang more.
            ORDER BY top5_avg DESC, best DESC, songs DESC, singer.name COLLATE NOCASE
            LIMIT ?
            """,
            session_params + (min_songs, limit),
        )
        return [dict(row) for row in rows]

    def get_song_leaderboard(self, song_id: int, limit: int = 10) -> list[dict]:
        """The best performances of one song, by anyone.

        Songs are matched by their lasting identity (YouTube id, or title)
        rather than their row in the songs table, so a song's high scores
        survive it being deleted and downloaded again.

        Returns:
            Rows of {singer, total, played_at}, best first.
        """
        rows = self.db.query(
            f"""
            SELECT
                singer.name AS singer,
                score.total,
                datetime(play.played_at, 'localtime') AS played_at
            FROM performance_scores AS score
            JOIN plays AS play ON play.id = score.play_id
            JOIN singers AS singer ON singer.id = play.singer_id
            WHERE {_COUNTS_ON_LEADERBOARD}
              -- The same song, by its lasting identity: its YouTube id if it
              -- has one, otherwise its title. (Play history groups songs the
              -- same way.)
              AND COALESCE('y:' || play.youtube_id, 't:' || LOWER(play.song_title)) = (
                  SELECT COALESCE('y:' || youtube_id, 't:' || LOWER(song_title))
                  FROM plays
                  WHERE song_id = ?
                  ORDER BY id DESC
                  LIMIT 1
              )
            ORDER BY score.total DESC, play.played_at
            LIMIT ?
            """,
            (song_id, limit),
        )
        return [dict(row) for row in rows]

    def get_song_records(self, places: int = 3, limit: int = 50) -> list[dict]:
        """Who has sung each song best: every scored song with its top singers.

        Each singer appears once per song, with their best score on it, so one
        person singing a song three times can't fill its whole podium.

        Args:
            places: How many singers to list per song.
            limit: How many songs, most recently sung first.

        Returns:
            Rows of {song, top}, where top is a list of {singer, total},
            best first. A tie goes to whoever reached that score first.
        """
        rows = self.db.query(
            f"""
            -- Step 1: every score that counts, with the song it was for. A song
            -- is matched by its lasting identity (its YouTube id if it has one,
            -- otherwise its title), as play history does, so its records
            -- survive it being deleted and downloaded again.
            WITH scored_plays AS (
                SELECT
                    COALESCE('y:' || play.youtube_id, 't:' || LOWER(play.song_title)) AS song,
                    play.song_title,
                    play.singer_id,
                    -- Plays are numbered in the order they happened, which
                    -- tells apart two plays in the same second.
                    play.id AS play_order,
                    score.total
                FROM performance_scores AS score
                JOIN plays AS play ON play.id = score.play_id
                WHERE {_COUNTS_ON_LEADERBOARD}
            ),

            -- Step 2: number each singer's tries at each song from their best
            -- down. Of two tries with the same score, the earlier comes first:
            -- that is when they reached it.
            tries_by_singer AS (
                SELECT
                    song,
                    singer_id,
                    total,
                    play_order,
                    ROW_NUMBER() OVER (
                        PARTITION BY song, singer_id ORDER BY total DESC, play_order
                    ) AS place_among_own_tries
                FROM scored_plays
            ),

            -- Each singer's best try at each song, and when they first got that score.
            best_per_singer AS (
                SELECT song, singer_id, total, play_order AS reached_best_at
                FROM tries_by_singer
                WHERE place_among_own_tries = 1
            ),

            -- Step 3: number the singers on each song from the best (1) down.
            -- A tie goes to whoever reached that score first.
            places_on_song AS (
                SELECT
                    song,
                    singer_id,
                    total,
                    ROW_NUMBER() OVER (
                        PARTITION BY song ORDER BY total DESC, reached_best_at
                    ) AS place
                FROM best_per_singer
            ),

            -- Step 4: each song's title (as it was last sung) and when it was
            -- last sung, to put the songs in order.
            songs AS (
                SELECT song, song_title, MAX(play_order) AS last_sung
                FROM scored_plays
                GROUP BY song
            )

            SELECT
                songs.song,
                songs.song_title,
                places_on_song.place,
                singer.name AS singer,
                places_on_song.total
            FROM places_on_song
            JOIN songs ON songs.song = places_on_song.song
            JOIN singers AS singer ON singer.id = places_on_song.singer_id
            WHERE places_on_song.place <= ?
              AND songs.song IN (SELECT song FROM songs ORDER BY last_sung DESC LIMIT ?)
            ORDER BY songs.last_sung DESC, songs.song, places_on_song.place
            """,
            (places, limit),
        )

        # One entry per song, its singers in order.
        records: list[dict] = []
        for row in rows:
            if not records or records[-1]["key"] != row["song"]:
                records.append({"key": row["song"], "song": row["song_title"], "top": []})
            records[-1]["top"].append({"singer": row["singer"], "total": row["total"]})
        for record in records:
            del record["key"]
        return records

    def get_personal_best(self, singer_name: str, exclude_play_id: int | None = None) -> int | None:
        """A singer's best score that counts, or None if they have none.

        Args:
            exclude_play_id: A performance to leave out. The score screen leaves
                out the one just scored, to see whether it is a new best.
        """
        rows = self.db.query(
            f"""
            SELECT MAX(score.total) AS best
            FROM performance_scores AS score
            JOIN plays AS play ON play.id = score.play_id
            JOIN singers AS singer ON singer.id = play.singer_id
            WHERE {_COUNTS_ON_LEADERBOARD}
              AND singer.name = ? COLLATE NOCASE
              AND play.id IS NOT ?
            """,
            (singer_name, exclude_play_id),
        )
        return rows[0]["best"]
