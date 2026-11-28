"""Hosted entry point: the crosswalk dashboard behind a passphrase (HTTP basic auth).
Set DASH_PASSPHRASE (and optionally DASH_USER, default "user") as Space secrets."""
import os

from dash_auth import BasicAuth

from pipeline.dashboard import app

BasicAuth(app, {os.environ.get("DASH_USER", "user"): os.environ["DASH_PASSPHRASE"]})
server = app.server
server.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(24)
