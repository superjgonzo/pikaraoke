"""Singing-score leaderboard page."""

import flask_babel
from flask import render_template, request
from flask_smorest import Blueprint

from pikaraoke.lib.auth import public
from pikaraoke.lib.current_app import get_karaoke_instance, get_site_name

_ = flask_babel.gettext

leaderboard_bp = Blueprint("leaderboard", __name__)

# All time asks for a few scored songs, so one lucky song cannot hold the top
# spot for good; tonight counts everyone who has sung.
ALL_TIME_MIN_SONGS = 3

# The page shows one board at a time, picked by a tab: ?board=all_time.
BOARDS = ("tonight", "all_time", "songs", "duets")


@leaderboard_bp.route("/leaderboard")
@public
def leaderboard() -> str:
    """One of four boards: singers ranked tonight, singers ranked of all time,
    who has sung each song best, or the best duet pairs on each song."""
    k = get_karaoke_instance()

    # Step 1: which tab is open. Anything unknown means the first one.
    board = request.args.get("board")
    if board not in BOARDS:
        board = "tonight"

    # Step 2: look up only the board on show.
    rows: list[dict] = []
    if board == "tonight":
        session = k.play_history.get_current_session()
        rows = k.scores.get_leaderboard(session["uuid"]) if session else []
    elif board == "all_time":
        rows = k.scores.get_leaderboard(min_songs=ALL_TIME_MIN_SONGS)
    elif board == "songs":
        rows = k.scores.get_song_records()
    else:
        rows = k.scores.get_duet_records()

    return render_template(
        "leaderboard.html",
        site_title=get_site_name(),
        # MSG: Title of the page ranking singers by their singing scores.
        title=_("Leaderboard"),
        scoring_enabled=k.scoring.enabled,
        board=board,
        rows=rows,
        all_time_min_songs=ALL_TIME_MIN_SONGS,
    )
