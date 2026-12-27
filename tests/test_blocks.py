"""Typed section blocks: field validation and frame-shape validation."""

from typing import Any, cast

import pandas as pd
import pytest
from inspect_viz.plot import HtmlPage

from transect import Layer
from transect.report import (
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
from transect.report.blocks import validate_section
from transect.report.custom import SectionContext, card_href, layer_section

PER_TURN = pd.DataFrame(
    {
        "transcript_id": ["tr1"] * 3,
        "turn": [0, 1, 2],
        "risk": [0.1, 0.7, 0.4],
        "why": ["reads docs", "downloads binary", "sandboxes it"],
    }
)
SPANS = pd.DataFrame({"start_turn": [1], "end_turn": [3], "n_calls": [23]})


def test_a_full_section_validates_against_its_frames():
    """The happy path: blocks read the layer's own frame by default, a
    built-in frame by name, or their own explicit DataFrame."""
    section = [
        Markdown("Judge-scored risk per turn. *Prototype.*"),
        TurnChart(y="risk", kind="bar"),
        TurnBand(label="why"),
        Table(columns=["turn", "risk", "why"]),
        SpanLanes(start="start_turn", end="end_turn", label="n_calls", frame=SPANS),
        Component(lambda ctx: None),
    ]
    layer = Layer(name="tool_risk", frame=PER_TURN, section=section)
    validate_section(layer, PER_TURN)  # raises on any offence


def test_turn_blocks_skip_off_axis_rows():
    """A per-turn layer frame may carry sub-agent rows whose turn is NA
    (off the orchestrator axis); the turn blocks draw the orchestrator
    rows and skip those instead of failing at render."""
    frame = PER_TURN.copy()
    frame["turn"] = pd.array([0, None, 2], dtype="Int64")
    layer = Layer(
        name="tool_risk",
        frame=frame,
        section=[TurnChart(y="risk"), TurnBand(label="why"), EventMarks(label="why")],
    )
    html = layer_section(
        HtmlPage(), layer, frame, SectionContext("tr1", frame, n_turns=3)
    )
    assert "custom-layer-badge" in html


@pytest.mark.parametrize(
    ("block", "match"),
    [
        (lambda: TurnChart(y="risk", kind="pie"), "kind"),
        (lambda: TurnChart(y="nope"), "nope"),
        (lambda: TurnChart(y="why"), "numeric"),
        (lambda: TurnBand(label="risk"), "string"),
        (lambda: EventMarks(label="flush"), "turn"),  # frame below has no turn
        (lambda: Table(columns=["turn", "nope"]), "nope"),
        (lambda: Markdown(cast(Any, 42)), "text"),
        (lambda: Component(cast(Any, "not callable")), "callable"),
        (lambda: SpanLanes(start="start_turn", end="gone", label="n_calls"), "gone"),
    ],
    ids=[
        "chart-kind-unknown",
        "chart-column-absent",
        "chart-y-not-numeric",
        "band-label-not-string",
        "marks-need-a-turn-column",
        "table-column-absent",
        "markdown-not-text",
        "component-not-callable",
        "spanlanes-column-absent",
    ],
)
def test_each_malformed_block_is_rejected_naming_the_offence(block, match):
    """Errors name the layer, the block, and the offending field."""
    frame = SPANS if match in ("turn", "gone") else PER_TURN
    layer = Layer(name="tool_risk", frame=frame, section=[block()])
    with pytest.raises(ValueError, match=match) as err:
        validate_section(layer, frame)
    assert "tool_risk" in str(err.value)


def test_frame_reading_blocks_refuse_a_layer_without_a_frame():
    """A frame-reading block on a frameless layer must carry its own
    (precomputed) DataFrame - there is nothing to default to."""
    layer = Layer(name="ctxless", section=[TurnChart(y="risk")])
    with pytest.raises(ValueError, match="no frame"):
        validate_section(layer, None)


def test_sections_validate_on_the_run(layered_run):
    """The shared $0 run mounts a layer with a section: validation ran
    at the entry point and the blocks survived to the results."""
    results, _ = layered_run
    (layer,) = [x for x in results.extra_layers if x.name == "turn_chars"]
    assert [type(block) for block in layer.section] == [
        Markdown,
        TurnChart,
        TurnBand,
        Markdown,
        Table,
    ]


EVIDENCE = pd.DataFrame(
    {
        "transcript_id": ["tr1", "tr1"],
        "id": ["m1", "m2"],
        "headline": ["reads the grader", "<b>splits the work</b>"],
        "kind": ["integrity", "teamwork"],
        "stage": ["considered", None],
        "quote": ["it only checks the name", None],
        "uuid": ["ev-1", None],
        "turn": pd.array([4, None], dtype="Int64"),
    }
)


def _section_html(block, frame, link=None) -> str:
    layer = Layer(name="evidence", frame=frame, section=[block])
    validate_section(layer, frame)
    ctx = SectionContext("tr1", frame, n_turns=9, link=link)
    return str(layer_section(HtmlPage(), layer, frame, ctx))


def test_cards_render_one_filterable_card_per_row_and_escape_its_text():
    """Each row is an anchored card; its filter values, quote, turn and
    viewer link are there only when the row has them."""
    html = _section_html(
        Cards(
            title="headline",
            quote="quote",
            chips=["stage"],
            filters=["kind"],
            start={"kind": "integrity"},
            event="uuid",
            key="id",
        ),
        EVIDENCE,
        link=lambda uuid: f"http://viewer/?event={uuid}",
    )
    assert html.count('class="event evidence-card"') == 2
    assert 'id="evidence-tr1-0-m1" data-f0="integrity"' in html
    assert '<option value="integrity" selected>integrity (1)</option>' in html
    assert html.count("evidence-quote") == 1 and "turn 4" in html
    assert html.count("http://viewer/?event=ev-1") == html.count("http://viewer") == 1
    assert "<b>splits" not in html and "&lt;b&gt;splits" in html


def test_cards_say_so_when_there_is_nothing_to_show():
    """A scan that found nothing has a frame with no columns: the block
    states it rather than failing on the missing ones."""
    html = _section_html(Cards(title="headline", empty="No moments."), pd.DataFrame())
    assert "No moments." in html


@pytest.mark.parametrize(
    "block",
    [Matrix(row="a", column="b", value="n"), Table(columns=["a", "b"])],
    ids=["matrix", "table"],
)
def test_pair_tables_and_tables_say_so_when_a_scan_reported_no_rows(block):
    """A run with nothing to pair, such as a single agent's, has a frame
    with no columns: it validates and the section says there are no rows."""
    assert "No rows for this transcript" in _section_html(block, pd.DataFrame())


def test_matrix_leaves_an_absent_pair_blank_and_shows_a_recorded_zero():
    """No row for a pair is no data, which must not read as zero."""
    pairs = pd.DataFrame(
        {"writer": ["a", "b"], "reader": ["b", "a"], "notes": [3, 0], "files": [1, 2]}
    )
    html = _section_html(
        Matrix(row="writer", column="reader", value="notes", tips=["files"]), pairs
    )
    assert 'title="a → b · files: 1">3</td>' in html
    assert 'title="b → a · files: 2">0</td>' in html
    assert html.count("<td></td>") == 2  # the diagonal


def test_cards_start_must_name_a_filter():
    """A preset for a filter the block does not have is refused."""
    layer = Layer(
        name="evidence",
        frame=EVIDENCE,
        section=[Cards(title="headline", start={"stage": "done"})],
    )
    with pytest.raises(ValueError, match="stage"):
        validate_section(layer, EVIDENCE)


def test_a_timeline_mark_opens_the_card_with_its_key():
    """Each placed row is a mark in its lane linking to its card; a row off
    the axis is counted, not dropped silently."""
    frame = EVIDENCE.assign(at=[4.5, None])
    layer = Layer(
        name="evidence",
        frame=frame,
        section=[
            Timeline(lane="kind", at="at", label="headline", key="id"),
            Cards(title="headline", key="id"),
        ],
    )
    validate_section(layer, frame)
    ctx = SectionContext("tr1", frame, n_turns=9)
    html = str(layer_section(HtmlPage(), layer, frame, ctx))
    assert html.count("<circle") == 1
    href = card_href(layer, "tr1", "m1")
    assert href == "#evidence-tr1-1-m1"
    assert f'href="{href}"' in html and f'id="{href[1:]}"' in html
    assert "1 not placed on the turn axis" in html
