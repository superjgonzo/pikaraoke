"""Singing-score leaderboard page."""

import flask_babel
from flask import render_template
from flask_smorest import Blueprint

from pikaraoke.lib.auth import public
from pikaraoke.lib.current_app import get_karaoke_instance, get_site_name

_ = flask_babel.gettext

leaderboard_bp = Blueprint("leaderboard", __name__)

# All time asks for a few scored songs, so one lucky song cannot hold the top
# spot for good; tonight counts everyone who has sung.
ALL_TIME_MIN_SONGS = 3


@leaderboard_bp.route("/leaderboard")
@public
def leaderboard() -> str:
    """Singers ranked by their singing scores, tonight and all time, and who
    has sung each song best."""
    k = get_karaoke_instance()
    session = k.play_history.get_current_session()
    return render_template(
        "leaderboard.html",
        site_title=get_site_name(),
        # MSG: Title of the page ranking singers by their singing scores.
        title=_("Leaderboard"),
        scoring_enabled=k.scoring.enabled,
        tonight=k.scores.get_leaderboard(session["uuid"]) if session else [],
        all_time=k.scores.get_leaderboard(min_songs=ALL_TIME_MIN_SONGS),
        all_time_min_songs=ALL_TIME_MIN_SONGS,
        song_records=k.scores.get_song_records(),
    )
