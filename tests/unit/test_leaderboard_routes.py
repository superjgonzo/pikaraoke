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


def render(client, board=None):
    url = f"/leaderboard?board={board}" if board else "/leaderboard"
    with patch("pikaraoke.routes.leaderboard.render_template", return_value="ok") as rendered:
        assert client.get(url).status_code == 200
    return rendered.call_args.kwargs


def test_tonight_is_the_first_tab(client, karaoke):
    karaoke.play_history.get_current_session.return_value = {"uuid": "night-1"}
    karaoke.scores.get_leaderboard.side_effect = lambda session_uuid=None, min_songs=1: [
        {"board": session_uuid}
    ]

    page = render(client)

    assert page["board"] == "tonight"
    assert page["rows"] == [{"board": "night-1"}]
    assert page["scoring_enabled"] is True


def test_no_session_means_an_empty_tonight(client, karaoke):
    karaoke.play_history.get_current_session.return_value = None

    assert render(client)["rows"] == []


def test_the_all_time_tab(client, karaoke):
    karaoke.scores.get_leaderboard.side_effect = lambda session_uuid=None, min_songs=1: [
        {"board": f"all-{min_songs}"}
    ]

    page = render(client, "all_time")

    assert page["board"] == "all_time"
    assert page["rows"] == [{"board": f"all-{ALL_TIME_MIN_SONGS}"}]


def test_the_songs_tab(client, karaoke):
    records = [{"song": "Jolene", "top": [{"singer": "Ana", "total": 90}]}]
    karaoke.scores.get_song_records.return_value = records

    page = render(client, "songs")

    assert page["board"] == "songs"
    assert page["rows"] == records


def test_the_duets_tab(client, karaoke):
    records = [{"song": "Jolene", "top": [{"singers": ["Ana", "Ben"], "together": 80}]}]
    karaoke.scores.get_duet_records.return_value = records

    page = render(client, "duets")

    assert page["board"] == "duets"
    assert page["rows"] == records


def test_an_unknown_tab_opens_tonight(client, karaoke):
    karaoke.play_history.get_current_session.return_value = None

    assert render(client, "nonsense")["board"] == "tonight"
