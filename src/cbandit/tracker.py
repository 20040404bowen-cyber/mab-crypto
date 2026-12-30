"""Builds the tracker page: one file, no internet needed to view it."""
import json
from pathlib import Path


def page(data, example=False):
    html = (Path(__file__).parent / "tracker.html").read_text(encoding="utf-8")
    blob = json.dumps({**data, "example": example}).replace("</", "<\\/")
    return html.replace("/*DATA*/null", blob)
