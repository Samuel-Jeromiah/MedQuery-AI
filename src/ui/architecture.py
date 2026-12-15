"""The Overview page's architecture diagram, drawn with HTML and CSS rather than an image.

Three lanes (the data pipeline, the UI and its agent, the evaluation). Each lane is a grid
(ui.flows.Lane): parts joined by arrows along a main row, and more parts joined to them above
and below. Every part shows its key facts, and a panel under its lane says what it does.

Each part is the label of a hidden radio button, one group per lane with its first part chosen
at the start. A click chooses a part, and CSS shows the chosen part's text in the panel: nothing
reloads and no script runs. The panel holds every part's text in one cell, so it is as tall as
the longest and a click never moves the page.

On a wide screen the grid places every part. On a phone each lane becomes one column in the
page's order: along the main row, each part followed by the parts joined to it, one step further
in each time, so they hang under what they're joined to. There the panel is hidden, and the
chosen part's text opens right under it.
"""
from __future__ import annotations

import re
from html import escape

import streamlit as st

from ui.flows import UP_DOWN, Lane, Node

KEY_PARTS = ("router", "supervisor", "tools", "writer")   # the LangGraph agent, drawn with a plum edge
LINK_ICONS = {"⇅": "swap_vert", "↓": "arrow_downward", "↑": "arrow_upward"}

CSS = """<style>
.mq-arch { display: flex; flex-direction: column; gap: 14px; color: #3A1F33; }
.mq-lane { background: #F8EDF3; border: 1px solid #EBD6E2; border-radius: 14px; padding: 14px 16px 16px; }
.mq-head { display: flex; align-items: baseline; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; }
.mq-num { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px;
          border-radius: 50%; background: #7A2E5B; color: #FFFFFF; font-size: 13px; font-weight: 700; }
.mq-title { font-weight: 700; font-size: 16px; }
.mq-note { color: #6E5367; font-size: 14px; }
.mq-row { display: grid; column-gap: 10px; row-gap: 4px; align-items: start; }
.mq-arch .mq-box { position: relative; min-width: 0; margin: 0; display: grid; column-gap: 8px;
          grid-template-columns: auto minmax(0, 1fr); padding: 10px 12px; background: #FFFFFF;
          border: 1px solid #EBD6E2; border-radius: 10px; cursor: pointer;
          transition: border-color 0.15s, background-color 0.15s; }
.mq-arch .mq-box:hover { border-color: #B98AA6; }
.mq-arch .mq-box.mq-key { border-left: 4px solid #7A2E5B; }
.mq-arch .mq-box:has(> .mq-pick:checked) { border-color: #7A2E5B; background: #FDF3F8;
          box-shadow: 0 0 0 1px #7A2E5B; }
.mq-arch .mq-box:has(> .mq-pick:focus-visible) { outline: 2px solid #7A2E5B; outline-offset: 3px; }
.mq-pick { position: absolute; top: 0; left: 0; width: 1px; height: 1px; margin: 0; opacity: 0;
           pointer-events: none; }
.mq-ic { font-family: 'Material Symbols Rounded'; font-size: 20px; line-height: 1.2; color: #7A2E5B; }
.mq-t { display: block; font-weight: 650; font-size: 15px; line-height: 1.3; }
.mq-s { display: block; color: #6E5367; font-size: 13px; line-height: 1.35; margin-top: 2px; }
.mq-d { display: none; grid-column: 2; margin-top: 6px; font-size: 14px; line-height: 1.5; }
.mq-d code, .mq-pd code { background: #F6E5EE; color: #5E2246; padding: 0 4px; border-radius: 4px;
                          font-size: 12.5px; }
.mq-panel { display: grid; margin-top: 12px; padding: 12px 16px; background: #FFFFFF;
            border: 1px solid #EBD6E2; border-radius: 10px; }
.mq-pd { grid-area: 1 / 1; visibility: hidden; font-size: 14px; line-height: 1.55; }
.mq-pt { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 15px; margin-bottom: 4px; }
.mq-arrow { position: relative; color: #8A6E80; font-size: 20px; line-height: 1; margin-top: 13px;
            text-align: center; }
.mq-link { position: relative; justify-self: center; align-self: center; line-height: 1; }
.mq-link .mq-ic { color: #8A6E80; font-size: 21px; line-height: 1; display: block; }
.mq-lab { position: absolute; white-space: nowrap; color: #6E5367; font-size: 11.5px; font-weight: 600;
          line-height: 1.2; }
.mq-arrow .mq-lab { bottom: 100%; left: 50%; transform: translateX(-50%); margin-bottom: 1px; }
.mq-link .mq-lab { left: 100%; top: 50%; transform: translateY(-50%); margin-left: 4px; }
.mq-att { min-width: 0; }
.mq-hook { display: none; color: #8A6E80; font-size: 18px; margin-top: 10px; }
.mq-hint { color: #6E5367; font-size: 13px; margin: 2px 0 0; }
.mq-narrow { display: none; }
@media (max-width: 760px) {
  .mq-row { display: flex; flex-direction: column; align-items: stretch; gap: 8px; }
  .mq-link, .mq-side, .mq-panel, .mq-wide { display: none; }
  .mq-narrow { display: inline; }
  .mq-box:has(> .mq-pick:checked) .mq-d { display: block; }
  .mq-arrow { align-self: center; margin: 0; display: inline-flex; align-items: center; gap: 6px; }
  .mq-arrow .mq-g { display: inline-block; transform: rotate(90deg); }
  .mq-arrow .mq-lab { position: static; transform: none; margin: 0; }
  .mq-att { display: flex; gap: 6px; }
  .mq-att .mq-box { flex: 1 1 0; }
  .mq-hook { display: inline; }
  .mq-l1 { margin-left: 10px; } .mq-l2 { margin-left: 30px; } .mq-l3 { margin-left: 50px; }
}
</style>"""


def _md(text: str) -> str:
    """The few markdown marks the details use (**bold**, *italic*, `code`), as HTML."""
    out = escape(text)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", out)
    return re.sub(r"\*([^*]+)\*", r"<i>\1</i>", out)


def _slug(key: str) -> str:
    """A part's key as it appears in class names and CSS."""
    return re.sub(r"[^a-z0-9_-]", "-", key.lower())


def _icon(node: Node) -> str:
    return escape(node.icon.removeprefix(":material/").removesuffix(":"))


def _at(row: int, column: int) -> str:
    return f' style="grid-column: {column + 1}; grid-row: {row + 1}"'


def _label(text: str) -> str:
    return f'<span class="mq-lab">{escape(text)}</span>' if text else ""


def _box(key: str, node: Node, lane: int, chosen: bool, place: str = "") -> str:
    """A part: the label of its lane's radio button. On a phone its text opens under it when chosen."""
    name = node.title + (f": {node.short}" if node.short else "")
    return (f'<label class="mq-box{" mq-key" if key in KEY_PARTS else ""}"{place}>'
            f'<input type="radio" class="mq-pick" name="mq-lane-{lane}" value="{_slug(key)}"'
            f'{" checked" if chosen else ""} aria-label="{escape(name)}">'
            f'<span class="mq-ic" aria-hidden="true">{_icon(node)}</span>'
            f'<span><span class="mq-t">{escape(node.title)}</span><span class="mq-s">{escape(node.short)}</span></span>'
            f'<span class="mq-d">{_md(node.details)}</span></label>')


def _hung(key: str, node: Node, lane: int, chosen: bool, row: int, column: int, level: int) -> str:
    """A part off the main row: on a phone it hangs under the part it's joined to."""
    return (f'<div class="mq-att mq-l{min(level, 3)}"{_at(row, column)}>'
            f'<span class="mq-hook" aria-hidden="true">↳</span>{_box(key, node, lane, chosen)}</div>')


def _connector(cell: str, row: int, column: int, main: bool) -> str:
    glyph, _, label = cell.partition(" ")
    if glyph in UP_DOWN:
        return (f'<span class="mq-link"{_at(row, column)} aria-hidden="true">'
                f'<span class="mq-ic">{LINK_ICONS[glyph]}</span>{_label(label)}</span>')
    return (f'<span class="mq-arrow{"" if main else " mq-side"}"{_at(row, column)} aria-hidden="true">'
            f'<span class="mq-g">{escape(glyph)}</span>{_label(label)}</span>')


def _panel(lane: Lane, nodes: dict[str, Node]) -> str:
    """Every part's text, stacked in one cell: CSS shows the chosen part's."""
    texts = "".join(f'<div class="mq-pd mq-pd-{_slug(key)}"><div class="mq-pt"><span class="mq-ic" '
                    f'aria-hidden="true">{_icon(nodes[key])}</span>{escape(nodes[key].title)}</div>'
                    f'{_md(nodes[key].details)}</div>' for key in lane.parts(nodes))
    return f'<div class="mq-panel" aria-live="polite">{texts}</div>'


def _rules(lanes: list[Lane], nodes: dict[str, Node]) -> str:
    """One CSS rule per part: when it's chosen, its text shows in its lane's panel."""
    keys = [_slug(key) for lane in lanes for key in lane.parts(nodes)]
    return ("<style>" + "".join(f'.mq-lane:has(.mq-pick[value="{k}"]:checked) .mq-pd-{k} {{ visibility: visible; }}\n'
                                for k in keys) + "</style>")


def _joins(lane: Lane, nodes: dict[str, Node]) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """For each part, the parts a connector joins it to: to the right, up, down, then to the left."""
    grid = lane.grid

    def cell(r: int, c: int) -> str:
        return grid[r][c] if 0 <= r < len(grid) and 0 <= c < len(grid[r]) else ""

    return {(r, c): [(r + 2 * dr, c + 2 * dc) for dr, dc in ((0, 1), (-1, 0), (1, 0), (0, -1))
                     if cell(r + dr, c + dc) and cell(r + 2 * dr, c + 2 * dc) in nodes]
            for r, row in enumerate(grid) for c, key in enumerate(row) if key in nodes}


def order(lane: Lane, nodes: dict[str, Node]) -> list[tuple[tuple[int, int], int]]:
    """The cells of the main row and the parts, in the page's order, each with how far in it hangs."""
    grid, main = lane.grid, lane.main
    joins, seen, out = _joins(lane, nodes), set(), []

    def hang(at: tuple[int, int], level: int) -> None:
        for nxt in joins[at]:
            if nxt not in seen and nxt[0] != main:
                seen.add(nxt)
                out.append((nxt, level))
                hang(nxt, level + 1)

    for c, key in enumerate(grid[main]):
        if key:
            out.append(((main, c), 0))
        if key in nodes:
            seen.add((main, c))
            hang((main, c), 1)
    out += [((r, c), 1) for r, row in enumerate(grid) for c, key in enumerate(row)
            if key in nodes and r != main and (r, c) not in seen]      # joined to nothing: last
    return out


def _lane(number: int, lane: Lane, nodes: dict[str, Node]) -> str:
    grid, main = lane.grid, lane.main
    parts, first = [], True
    for (r, c), level in order(lane, nodes):
        key = grid[r][c]
        if key not in nodes:
            parts.append(_connector(key, r, c, main=True))
            continue
        part = (key, nodes[key], number, first)          # the lane's first part starts chosen
        parts.append(_box(*part, _at(r, c)) if r == main else _hung(*part, r, c, level))
        first = False
    parts += [_connector(cell, r, c, main=False) for r, row in enumerate(grid) if r != main
              for c, cell in enumerate(row) if cell and cell not in nodes]   # hidden on a phone
    columns = " ".join("minmax(0, 1fr)" if c % 2 == 0 else "auto" for c in range(len(grid[main])))
    return (f'<section class="mq-lane" aria-label="{escape(lane.label)}"><div class="mq-head">'
            f'<span class="mq-num">{number}</span><span class="mq-title">{escape(lane.label)}</span>'
            f'<span class="mq-note">{escape(lane.note)}</span></div>'
            f'<div class="mq-row" role="radiogroup" aria-label="Parts of {escape(lane.label)}" '
            f'style="grid-template-columns: {columns}">{"".join(parts)}</div>{_panel(lane, nodes)}</section>')


def html(lanes: list[Lane], nodes: dict[str, Node]) -> str:
    body = "".join(_lane(i, lane, nodes) for i, lane in enumerate(lanes, start=1))
    return (f'{_rules(lanes, nodes)}<div class="mq-arch">{body}<p class="mq-hint">'
            '<span class="mq-wide">Click any part to read what it does, below its lane.</span>'
            '<span class="mq-narrow">Tap any part to read what it does.</span> '
            'The parts with a plum edge are the LangGraph agent.</p></div>')


def show(lanes: list[Lane], nodes: dict[str, Node]) -> None:
    st.html(CSS + html(lanes, nodes))
