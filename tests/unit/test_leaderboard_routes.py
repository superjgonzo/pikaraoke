"""Tests for the leaderboard page."""

from unittest.mock import MagicMock, patch

import pytest
from flask import Flask
from flask_babel import Babel

from pikaraoke.lib.admin_auth import AdminAuth
from pikaraoke.lib.auth import install_auth_gate, public
from pikaraoke.lib.preference_manager import PreferenceManager
from pikaraoke.routes.leaderboard import ALL_TIME_MIN_SONGS, leaderboard_bp


@pytest.fixture
def client(tmp_path):
    auth = AdminAuth(PreferenceManager(str(tmp_path / "config.ini")))
    auth.set_password("secret")
    app = Flask(__name__)
    app.secret_key = auth.secret_key
    app.config["ADMIN_AUTH"] = auth
    app.config["SITE_NAME"] = "PiKaraoke"
    Babel(app)
    app.register_blueprint(leaderboard_bp)
    app.add_url_rule("/", endpoint="home.home", view_func=public(lambda: "home"))
    install_auth_gate(app)
    return app.test_client()


@pytest.fixture
def karaoke():
    with patch("pikaraoke.routes.leaderboard.get_karaoke_instance") as get_instance:
        k = MagicMock()
        k.scoring.enabled = True
        get_instance.return_value = k
        yield k


def render(client):
    with patch("pikaraoke.routes.leaderboard.render_template", return_value="ok") as rendered:
        assert client.get("/leaderboard").status_code == 200
    return rendered.call_args.kwargs


def test_guests_can_see_tonight_and_all_time(client, karaoke):
    karaoke.play_history.get_current_session.return_value = {"uuid": "night-1"}
    karaoke.scores.get_leaderboard.side_effect = lambda session_uuid=None, min_songs=1: [
        {"board": session_uuid or f"all-{min_songs}"}
    ]

    page = render(client)

    assert page["tonight"] == [{"board": "night-1"}]
    assert page["all_time"] == [{"board": f"all-{ALL_TIME_MIN_SONGS}"}]
    assert page["scoring_enabled"] is True


def test_guests_can_see_the_best_by_song(client, karaoke):
    karaoke.play_history.get_current_session.return_value = None
    karaoke.scores.get_leaderboard.return_value = []
    records = [{"song": "Jolene", "top": [{"singer": "Ana", "total": 90}]}]
    karaoke.scores.get_song_records.return_value = records

    assert render(client)["song_records"] == records


def test_no_session_means_an_empty_tonight(client, karaoke):
    karaoke.play_history.get_current_session.return_value = None
    karaoke.scores.get_leaderboard.return_value = []

    assert render(client)["tonight"] == []
