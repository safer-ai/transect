"""Typed report blocks: what a user layer's section is made of.

Every viz block takes an optional ``frame`` override (default: the
layer's own frame). At render an override is cut to the transcript
when it carries ``transcript_id``, and broadcasts as-is otherwise.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from transect.tags import _taggable

_CHART_KINDS = ("bar", "line", "step", "area")


@dataclass(frozen=True)
class TurnChart:
    """A numeric per-turn series on the orchestrator turn axis."""

    y: str
    kind: str = "bar"
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class TurnBand:
    """A unit-height coloured band from a categorical per-turn column
    (the phase-band shape)."""

    label: str
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class SpanLanes:
    """Swimlane rectangles from one row per span; ``start`` / ``end``
    name orchestrator-turn columns (``subagents.anchor_turn`` /
    ``end_turn``, say), not timestamps."""

    start: str
    end: str
    label: str
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class EventMarks:
    """Dashed vertical rules at event turns (the flush shape);
    ``label`` is the legend text."""

    label: str
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class Table:
    """A sortable table; ``columns`` selects and orders, None = all."""

    columns: list[str] | None = None
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class Cards:
    """One evidence card per row: a claim and what it rests on.

    Every field but ``chips``, ``details``, ``filters``, ``start``,
    ``noun`` and ``empty`` names a column. ``quote`` renders as a
    quotation, ``context`` folded, ``details`` as labelled lines;
    ``color`` tints the card's edge by value; ``event`` holds an event
    uuid, linked when a Scout viewer is running; ``key`` makes the card's
    anchor id, so another page can link to it. Each ``filters`` column
    gets a select above the cards, set to ``start[column]`` when given.
    A ``turn`` column is shown when the frame has one."""

    title: str
    body: str | None = None
    quote: str | None = None
    context: str | None = None
    chips: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    filters: list[str] = field(default_factory=list)
    start: dict[str, str] = field(default_factory=dict)
    color: str | None = None
    event: str | None = None
    key: str | None = None
    noun: str = "cards"
    empty: str = "Nothing recorded."
    frame: pd.DataFrame | None = None

    def columns(self) -> list[str]:
        """Every column the block reads."""
        named = (
            self.title,
            self.body,
            self.quote,
            self.context,
            self.color,
            self.event,
            self.key,
            *self.chips,
            *self.details,
            *self.filters,
        )
        return [name for name in named if name]


@dataclass(frozen=True)
class Timeline:
    """One lane per ``lane`` value, in natural order, and one mark per row,
    on the turn axis.

    ``at`` is a position in turns and may be fractional, so rows on one
    turn can sit side by side; a row without one is left out and counted
    below the chart. ``label`` is the mark's tooltip and ``color`` its
    category. With ``key``, each mark links to the card of the same key in
    the section's next `Cards` block that reads the same column as its
    ``key``."""

    lane: str
    at: str
    label: str
    color: str | None = None
    key: str | None = None
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class Matrix:
    """A pair table: ``value`` for each ``row`` and ``column`` value, one
    frame row per pair, shaded by its share of the largest. ``tips`` are
    columns shown on hover."""

    row: str
    column: str
    value: str
    tips: list[str] = field(default_factory=list)
    frame: pd.DataFrame | None = None


@dataclass(frozen=True)
class Markdown:
    """Markdown prose; ``text`` may be a string or a callable of the
    section context. The text is markup, interpolated transcript
    strings included: raw HTML is escaped, an image renders as its
    alt text (the page must never fetch a transcript-chosen URL), and
    headings are demoted below the section title."""

    text: str | Callable[[Any], str]


@dataclass(frozen=True)
class Component:
    """The escape hatch: ``fn(ctx)`` returns an inspect-viz Component;
    ``ctx`` is the `SectionContext` (transcript_id, the layer's frame
    slice, n_turns: the orchestrator turn count)."""

    fn: Callable[[Any], Any]


BLOCK_TYPES = (
    TurnChart,
    TurnBand,
    SpanLanes,
    EventMarks,
    Table,
    Cards,
    Timeline,
    Matrix,
    Markdown,
    Component,
)


def validate_blocks_static(layer) -> None:
    """Section validation, run before anything is spent."""
    for i, block in enumerate(layer.section or []):
        where = f"layer {layer.name!r} section[{i}]"
        if not isinstance(block, BLOCK_TYPES):
            names = ", ".join(t.__name__ for t in BLOCK_TYPES)
            raise ValueError(
                f"{where}: {type(block).__name__} is not a section block "
                f"(one of {names}; raw HTML is deliberately not accepted)"
            )
        if isinstance(block, TurnChart) and block.kind not in _CHART_KINDS:
            raise ValueError(
                f"{where}: unknown chart kind {block.kind!r} "
                f"(one of {', '.join(_CHART_KINDS)})"
            )
        if isinstance(block, Markdown) and not (
            isinstance(block.text, str) or callable(block.text)
        ):
            raise ValueError(f"{where}: Markdown text must be a string or a callable")
        if isinstance(block, Cards) and not set(block.start) <= set(block.filters):
            unknown = sorted(set(block.start) - set(block.filters))
            raise ValueError(f"{where}: start names {unknown}, which filters does not")
        if isinstance(block, Component) and not callable(block.fn):
            raise ValueError(f"{where}: Component fn must be callable")


def validate_section(
    layer,
    own_frame: pd.DataFrame | None,
) -> None:
    """Full section validation: the static half plus every
    frame-reading block's shape against the frame it will read."""
    validate_blocks_static(layer)
    for i, block in enumerate(layer.section or []):
        where = f"layer {layer.name!r} section[{i}] {type(block).__name__}"
        if isinstance(block, (Markdown, Component)):
            continue
        frame = _resolve(block.frame, own_frame, where)
        if isinstance(block, (TurnChart, TurnBand, EventMarks)):
            _need(frame, "turn", where)
        if isinstance(block, TurnChart):
            _need(frame, block.y, where)
            if not pd.api.types.is_numeric_dtype(frame[block.y]):
                raise ValueError(f"{where}: column {block.y!r} must be numeric")
        elif isinstance(block, TurnBand):
            _need(frame, block.label, where)
            # same closed-vocabulary fence as a tag family (tags.py)
            if not _taggable(frame[block.label]):
                raise ValueError(
                    f"{where}: column {block.label!r} must be string/categorical"
                )
        elif isinstance(block, SpanLanes):
            for column in (block.start, block.end, block.label):
                _need(frame, column, where)
        elif isinstance(block, (Cards, Timeline, Matrix, Table)) and not len(frame):
            continue  # a scan with nothing to report gives a frame with no columns
        elif isinstance(block, Cards):
            for column in block.columns():
                _need(frame, column, where)
        elif isinstance(block, Timeline):
            for name in (block.lane, block.at, block.label, block.color, block.key):
                if name:
                    _need(frame, name, where)
            if not pd.api.types.is_numeric_dtype(frame[block.at]):
                raise ValueError(f"{where}: column {block.at!r} must be numeric")
        elif isinstance(block, Matrix):
            for column in (block.row, block.column, block.value, *block.tips):
                _need(frame, column, where)
            if not pd.api.types.is_numeric_dtype(frame[block.value]):
                raise ValueError(f"{where}: column {block.value!r} must be numeric")
        elif isinstance(block, Table) and block.columns is not None:
            for column in block.columns:
                _need(frame, column, where)


def _resolve(
    ref: pd.DataFrame | None,
    own_frame: pd.DataFrame | None,
    where: str,
) -> pd.DataFrame:
    if isinstance(ref, pd.DataFrame):
        return ref
    if own_frame is None:
        raise ValueError(f"{where}: the layer has no frame to read")
    return own_frame


def _need(frame: pd.DataFrame, column: str, where: str) -> None:
    if column not in frame.columns:
        raise ValueError(f"{where}: column {column!r} is not in the frame")
