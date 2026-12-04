"""Singing scores: storage, song keys, and leaderboards."""

from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.play_history_manager import _SONG_KEY
from pikaraoke.lib.vocal_scorer import SCORER_VERSION, PerformanceScore

# Created here rather than in KaraokeDatabase._SCHEMA so this fork never claims a
# schema version number upstream may later use for something else: CREATE TABLE
# IF NOT EXISTS needs no migration, only ALTERs do.
#
# Keyed on the play, with no singer column of its own: the singer is the play's,
# so a singer merge (which repoints plays) carries scores along with no extra
# step, and deleting a play or a session's plays cascades its score away.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS performance_scores (
    play_id INTEGER PRIMARY KEY REFERENCES plays(id) ON DELETE CASCADE,
    -- NULL when there was too little singing to judge.
    total INTEGER,
    -- NULL when the song's key is unknown.
    in_key INTEGER,
    intonation INTEGER,
    participation INTEGER NOT NULL,
    voiced_seconds REAL NOT NULL,
    mic_channel TEXT NOT NULL,
    -- Which formula produced the row, so scores can be recomputed after tuning.
    scorer_version INTEGER NOT NULL,
    scored_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

# Rankable: a scored performance of a song sung through. Skips stay off the board.
_RANKABLE = "ps.total IS NOT NULL AND p.completed = 1"


class ScoreManager:
    """Stores performance scores and ranks singers by them."""

    def __init__(self, db: KaraokeDatabase) -> None:
        self.db = db
        self.db.execute(_SCHEMA)

    def save(self, play_id: int, score: PerformanceScore) -> None:
        """Store a play's score, replacing any earlier one for the same play."""
        self.db.execute(
            "INSERT OR REPLACE INTO performance_scores (play_id, total, in_key, intonation, "
            "participation, voiced_seconds, mic_channel, scorer_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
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
        """A play's stored score, or None if it was never scored."""
        rows = self.db.query("SELECT * FROM performance_scores WHERE play_id = ?", (play_id,))
        return dict(rows[0]) if rows else None

    def get_song_key(self, song_id: int) -> str | None:
        """The song's detected key ("A", "F#m"), or None until detected."""
        rows = self.db.query("SELECT musical_key FROM songs WHERE id = ?", (song_id,))
        return rows[0]["musical_key"] if rows else None

    def set_song_key(self, song_id: int, key: str) -> None:
        self.db.execute(
            "UPDATE songs SET musical_key = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (key, song_id),
        )

    def get_leaderboard(
        self, session_uuid: str | None = None, min_songs: int = 1, limit: int = 20
    ) -> list[dict]:
        """Singers ranked by the average of their five best scores.

        Averaging the top five rewards a singer who is good across songs over one
        lucky performance, while not punishing a bad song they tried for fun.
        best is shown alongside it.

        Args:
            session_uuid: Rank one session ("tonight") instead of all time.
            min_songs: Scored songs a singer needs to appear, so one fluke cannot
                top the all-time board.
            limit: Rows to return.
        """
        session_filter = ""
        params: tuple = ()
        if session_uuid:
            session_filter = "AND p.session_id = (SELECT id FROM sessions WHERE uuid = ?)"
            params = (session_uuid,)
        rows = self.db.query(
            f"""
            WITH scored AS (
                SELECT p.singer_id, ps.total,
                       ROW_NUMBER() OVER (
                           PARTITION BY p.singer_id ORDER BY ps.total DESC
                       ) AS nth_best
                FROM performance_scores ps
                JOIN plays p ON p.id = ps.play_id
                WHERE {_RANKABLE} {session_filter}
            )
            SELECT si.name AS singer,
                   ROUND(AVG(CASE WHEN nth_best <= 5 THEN total END), 1) AS top5_avg,
                   MAX(total) AS best,
                   COUNT(*) AS songs
            FROM scored
            JOIN singers si ON si.id = scored.singer_id
            GROUP BY scored.singer_id
            HAVING COUNT(*) >= ?
            ORDER BY top5_avg DESC, best DESC, songs DESC, si.name COLLATE NOCASE
            LIMIT ?
            """,
            params + (min_songs, limit),
        )
        return [dict(row) for row in rows]

    def get_song_leaderboard(self, song_id: int, limit: int = 10) -> list[dict]:
        """The best performances of one song, by anyone.

        Matched on the play's durable song identity rather than song_id, so a
        song's high scores survive it being re-downloaded under a new row.
        """
        rows = self.db.query(
            f"""
            SELECT si.name AS singer, ps.total, datetime(p.played_at, 'localtime') AS played_at
            FROM performance_scores ps
            JOIN plays p ON p.id = ps.play_id
            JOIN singers si ON si.id = p.singer_id
            WHERE {_RANKABLE}
              AND {_SONG_KEY} = (
                  SELECT COALESCE('y:' || youtube_id, 't:' || LOWER(song_title))
                  FROM plays WHERE song_id = ? ORDER BY id DESC LIMIT 1
              )
            ORDER BY ps.total DESC, p.played_at
            LIMIT ?
            """,
            (song_id, limit),
        )
        return [dict(row) for row in rows]

    def get_personal_best(self, singer_name: str, exclude_play_id: int | None = None) -> int | None:
        """A singer's best rankable score, optionally ignoring one play.

        Excluding the play just scored is how the score screen tells whether it
        is a new personal best.
        """
        rows = self.db.query(
            f"""
            SELECT MAX(ps.total) AS best
            FROM performance_scores ps
            JOIN plays p ON p.id = ps.play_id
            JOIN singers si ON si.id = p.singer_id
            WHERE {_RANKABLE} AND si.name = ? COLLATE NOCASE AND p.id IS NOT ?
            """,
            (singer_name, exclude_play_id),
        )
        return rows[0]["best"]
