"""Saving singing scores, remembering each song's key, and the leaderboards.

Scores live in their own tables:
- performance_scores: one row per performance (a "play" in PiKaraoke's play
  history), for whoever queued the song.
- duet_partners: when someone sang with them on mic 2, who that was and
  their score.
"""

from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.singing_scores.judging import SCORER_VERSION, PerformanceScore

# Why these tables are created here, and not in KaraokeDatabase with the rest:
# upstream PiKaraoke numbers its database versions, and this fork must never
# claim a version number upstream might later use. "CREATE TABLE IF NOT
# EXISTS" needs no version number at all.
#
# Why performance_scores has no singer column: the singer belongs to the play.
# So merging two singers (which moves their plays) brings their scores along
# automatically, and deleting a play deletes its score too (ON DELETE CASCADE).
_CREATE_SCORES_TABLE = """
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

# A duet: the play belongs to whoever queued the song (mic 1), and this row
# says who sang with them on mic 2, with mic 2's score. A play has at most one
# partner. The partner is a singer of their own, so their score counts on the
# leaderboards like any other.
_CREATE_DUET_PARTNERS_TABLE = """
CREATE TABLE IF NOT EXISTS duet_partners (
    play_id INTEGER PRIMARY KEY REFERENCES plays(id) ON DELETE CASCADE,
    -- Deleting a singer deletes the duets they sang on mic 2.
    singer_id INTEGER NOT NULL REFERENCES singers(id) ON DELETE CASCADE,
    -- Mic 2's score, as in performance_scores. NULL when there was too little
    -- singing on mic 2 to judge.
    total INTEGER,
    in_key INTEGER,
    intonation INTEGER,
    participation INTEGER NOT NULL,
    voiced_seconds REAL NOT NULL,
    scorer_version INTEGER NOT NULL,
    scored_at TEXT DEFAULT CURRENT_TIMESTAMP
)
"""

# Every scored performance, solo or duet, one row per singer: whoever queued
# the song, plus their duet partner when they had one. The leaderboards read
# from this, so a duet partner's score counts for them like a solo would.
_EVERY_PERFORMANCE = """
    SELECT
        play.id AS play_id,
        play.singer_id,
        play.session_id,
        play.youtube_id,
        play.song_title,
        play.completed,
        score.total
    FROM performance_scores AS score
    JOIN plays AS play ON play.id = score.play_id

    UNION ALL

    SELECT
        play.id AS play_id,
        partner.singer_id,
        play.session_id,
        play.youtube_id,
        play.song_title,
        play.completed,
        partner.total
    FROM duet_partners AS partner
    JOIN plays AS play ON play.id = partner.play_id
"""

# A performance counts on the leaderboards only if it got a score and the song
# was sung to the end. Skipped songs stay off the board.
_COUNTS_ON_LEADERBOARD = "performance.total IS NOT NULL AND performance.completed = 1"

# A song's lasting identity: its YouTube id if it has one, otherwise its title.
# Play history groups songs the same way, so a song's records survive it being
# deleted and downloaded again.
_SONG_IDENTITY = "COALESCE('y:' || performance.youtube_id, 't:' || LOWER(performance.song_title))"

# The leaderboard ranks singers by the average of their best few scores.
_BEST_SCORES_AVERAGED = 5


def together_score(first: int | None, second: int | None) -> int | None:
    """A duet's team score: the two singers' scores averaged, halves rounded up.

    None unless both mics were judged. (The leaderboard's duet query works it
    out the same way, in SQL.)
    """
    if first is None or second is None:
        return None
    return (first + second + 1) // 2


class ScoreManager:
    """Saves performance scores and ranks singers by them."""

    def __init__(self, db: KaraokeDatabase) -> None:
        self.db = db
        self.db.execute(_CREATE_SCORES_TABLE)
        self.db.execute(_CREATE_DUET_PARTNERS_TABLE)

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

    def save_duet_partner(self, play_id: int, singer_id: int, score: PerformanceScore) -> None:
        """Save who sang mic 2 on a performance, and their score."""
        self.db.execute(
            """
            INSERT OR REPLACE INTO duet_partners (
                play_id, singer_id, total, in_key, intonation, participation,
                voiced_seconds, scorer_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                play_id,
                singer_id,
                score.total,
                score.in_key,
                score.intonation,
                score.participation,
                score.voiced_seconds,
                SCORER_VERSION,
            ),
        )

    def get_duet_partner(self, play_id: int) -> dict | None:
        """A performance's mic 2 singer and score, or None if it wasn't a duet."""
        rows = self.db.query(
            """
            SELECT singer.name AS singer, partner.*
            FROM duet_partners AS partner
            JOIN singers AS singer ON singer.id = partner.singer_id
            WHERE partner.play_id = ?
            """,
            (play_id,),
        )
        return dict(rows[0]) if rows else None

    def move_duets(self, from_singer_id: int, to_singer_id: int) -> None:
        """Hand one singer's duet appearances to another, when an admin merges
        the two. (Their own plays move with the merge already.)"""
        self.db.execute(
            "UPDATE duet_partners SET singer_id = ? WHERE singer_id = ?",
            (to_singer_id, from_singer_id),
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
            only_this_session = (
                "AND performance.session_id = (SELECT id FROM sessions WHERE uuid = ?)"
            )
            session_params = (session_uuid,)

        rows = self.db.query(
            f"""
            -- Step 1: every score that counts, solo or duet, numbered per
            -- singer from their best (1) downwards.
            WITH ranked_scores AS (
                SELECT
                    performance.singer_id,
                    performance.total,
                    ROW_NUMBER() OVER (
                        PARTITION BY performance.singer_id
                        ORDER BY performance.total DESC
                    ) AS place_among_own_scores
                FROM ({_EVERY_PERFORMANCE}) AS performance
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

    def get_song_records(self, places: int = 3) -> list[dict]:
        """Who has sung each song best: every scored song with its top singers.

        Each singer appears once per song, with their best score on it, so one
        person singing a song three times can't fill its whole podium.

        Args:
            places: How many singers to list per song.

        Returns:
            Rows of {song, top}, most recently sung song first, where top is
            a list of {singer, total}, best first. A tie goes to whoever
            reached that score first. Every scored song is listed, so the
            page's search can find any of them.
        """
        rows = self.db.query(
            f"""
            -- Step 1: every score that counts, solo or duet, with the song it
            -- was for (by its lasting identity, so a song's records survive it
            -- being deleted and downloaded again).
            WITH scored_plays AS (
                SELECT
                    {_SONG_IDENTITY} AS song,
                    performance.song_title,
                    performance.singer_id,
                    -- Plays are numbered in the order they happened, which
                    -- tells apart two plays in the same second.
                    performance.play_id AS play_order,
                    performance.total
                FROM ({_EVERY_PERFORMANCE}) AS performance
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
            ORDER BY songs.last_sung DESC, songs.song, places_on_song.place
            """,
            (places,),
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
            SELECT MAX(performance.total) AS best
            FROM ({_EVERY_PERFORMANCE}) AS performance
            JOIN singers AS singer ON singer.id = performance.singer_id
            WHERE {_COUNTS_ON_LEADERBOARD}
              AND singer.name = ? COLLATE NOCASE
              AND performance.play_id IS NOT ?
            """,
            (singer_name, exclude_play_id),
        )
        return rows[0]["best"]

    def get_duet_records(self, places: int = 3) -> list[dict]:
        """The best duets on each song: every song sung as a judged duet, with
        its best pairs by their together score.

        Each pair appears once per song, with their best together score, and a
        pair is the same whichever of them held mic 1.

        Args:
            places: How many pairs to list per song.

        Returns:
            Rows of {song, top}, most recently sung song first, where top is a
            list of {singers: [mic 1, mic 2], together}, best first. A tie goes
            to whoever reached that score first.
        """
        rows = self.db.query(
            f"""
            -- Step 1: every duet that counts, with both singers judged, and its
            -- together score: the two averaged, halves rounded up (as
            -- together_score() does).
            WITH duets AS (
                SELECT
                    {_SONG_IDENTITY} AS song,
                    performance.song_title,
                    performance.id AS play_order,
                    performance.singer_id AS mic_1_singer_id,
                    partner.singer_id AS mic_2_singer_id,
                    -- The pair, the same whichever of them held mic 1.
                    MIN(performance.singer_id, partner.singer_id) AS pair_first,
                    MAX(performance.singer_id, partner.singer_id) AS pair_second,
                    (score.total + partner.total + 1) / 2 AS together
                -- Named "performance" so the song identity above reads it.
                FROM plays AS performance
                JOIN performance_scores AS score ON score.play_id = performance.id
                JOIN duet_partners AS partner ON partner.play_id = performance.id
                WHERE performance.completed = 1
                  AND score.total IS NOT NULL
                  AND partner.total IS NOT NULL
            ),

            -- Step 2: each pair's best duet on each song (the earliest, if
            -- they matched it later).
            tries_by_pair AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY song, pair_first, pair_second
                        ORDER BY together DESC, play_order
                    ) AS place_among_own_tries
                FROM duets
            ),

            -- Step 3: number the pairs on each song from the best (1) down.
            places_on_song AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY song ORDER BY together DESC, play_order
                    ) AS place
                FROM tries_by_pair
                WHERE place_among_own_tries = 1
            ),

            -- Step 4: each song's title and when it was last sung as a duet.
            songs AS (
                SELECT song, song_title, MAX(play_order) AS last_sung
                FROM duets
                GROUP BY song
            )

            SELECT
                songs.song,
                songs.song_title,
                mic_1.name AS mic_1_singer,
                mic_2.name AS mic_2_singer,
                places_on_song.together
            FROM places_on_song
            JOIN songs ON songs.song = places_on_song.song
            JOIN singers AS mic_1 ON mic_1.id = places_on_song.mic_1_singer_id
            JOIN singers AS mic_2 ON mic_2.id = places_on_song.mic_2_singer_id
            WHERE places_on_song.place <= ?
            ORDER BY songs.last_sung DESC, songs.song, places_on_song.place
            """,
            (places,),
        )

        # One entry per song, its pairs in order.
        records: list[dict] = []
        for row in rows:
            if not records or records[-1]["key"] != row["song"]:
                records.append({"key": row["song"], "song": row["song_title"], "top": []})
            records[-1]["top"].append(
                {
                    "singers": [row["mic_1_singer"], row["mic_2_singer"]],
                    "together": row["together"],
                }
            )
        for record in records:
            del record["key"]
        return records
