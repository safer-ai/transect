"""The transect HTML report."""

from transect.report._jinja import jinja_env
from transect.report.blocks import (
    Cards,
    Component,
    EventMarks,
    Markdown,
    Matrix,
    SpanLanes,
    Table,
    Timeline,
    TurnBand,
    TurnChart,
)
from transect.report.custom import card_href
from transect.report.render import SECTION_KEYS, render_report

__all__ = [
    "SECTION_KEYS",
    "Cards",
    "Component",
    "EventMarks",
    "Markdown",
    "Matrix",
    "SpanLanes",
    "Table",
    "Timeline",
    "TurnBand",
    "TurnChart",
    "card_href",
    "jinja_env",
    "render_report",
]
