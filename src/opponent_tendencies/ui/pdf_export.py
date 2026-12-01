"""Render a finished :class:`Report` as a print-ready scouting PDF.

Like ``ui/render.py`` this module only places already-validated contract data on
a page. It never recomputes a statistic, reorders evidence, or hides a warning.
Evidence IDs are opaque hashes, so the body cites them as numbered markers
(``[1]``) that point at the evidence appendix at the end of the document.

Layout: a full-bleed team-colored cover band on page one, a running header and
"Page X of Y" footer on every page, findings as numbered rows, statistics packed
two tables per row and grouped by metric, and appendix tables for warnings and
evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import FILL_NON_ZERO, Canvas
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import Flowable

from opponent_tendencies.models import (
    TEAM_DISPLAY_NAMES,
    AgentFinding,
    Confidence,
    Conflict,
    EvidenceRef,
    Game,
    IssueSeverity,
    Observation,
    Report,
    SplitDimension,
    StatTable,
    Team,
    Tendency,
    TendencyDirection,
)
from opponent_tendencies.ui.graphics import (
    FOOTBALL_VIEWBOX,
    HELMET_VIEWBOX,
    VectorPart,
    football_parts,
    helmet_parts,
    team_theme,
)
from opponent_tendencies.ui.render import agent_label, analyzed_scrimmage_plays, format_stat_value

__all__ = ["build_report_pdf", "report_pdf_filename"]

_INK = colors.HexColor("#1f2933")
_MUTED = colors.HexColor("#616e7c")
_RULE = colors.HexColor("#d9dee4")
_BAND = colors.HexColor("#f4f6f8")
_WARN_BG = colors.HexColor("#fff7e0")
_WARN_EDGE = colors.HexColor("#d9a400")
_MUTED_HEX = "#616e7c"

_CONFIDENCE_COLORS: dict[Confidence, str] = {
    Confidence.HIGH: "#1e7d4f",
    Confidence.MEDIUM: "#a86b00",
    Confidence.LOW: "#b42318",
}
_SEVERITY_COLORS: dict[IssueSeverity, str] = {
    IssueSeverity.ERROR: "#b42318",
    IssueSeverity.WARNING: "#a86b00",
    IssueSeverity.INFO: "#3b6ea5",
}
_DIRECTION_LABELS: dict[TendencyDirection, str] = {
    TendencyDirection.INCREASE: "Trending up",
    TendencyDirection.DECREASE: "Trending down",
    TendencyDirection.STABLE: "Stable",
    TendencyDirection.MIXED: "Mixed trend",
}
_SPLIT_LABELS: dict[SplitDimension, str] = {
    SplitDimension.OVERALL: "Overall",
    SplitDimension.DOWN: "By down",
    SplitDimension.DISTANCE_BUCKET: "By distance to go",
    SplitDimension.FIELD_POSITION: "By field position",
    SplitDimension.RED_ZONE: "Red zone",
    SplitDimension.WEEK: "By week",
}

_PAGE_W, _PAGE_H = LETTER
_MARGIN = 0.75 * inch
_TOP = 0.85 * inch
_BOTTOM = 0.8 * inch
_CONTENT_W = _PAGE_W - 2 * _MARGIN
_BAND_H = 1.65 * inch
_GUTTER = 0.25 * inch


def report_pdf_filename(report: Report) -> str:
    weeks = "-".join(str(week) for week in report.weeks)
    return f"{report.opponent.value}_{report.season}_weeks_{weeks}_scouting_report.pdf"


def build_report_pdf(report: Report) -> bytes:
    """Return the PDF bytes for ``report``."""

    buffer = BytesIO()
    theme = team_theme(report.opponent)
    accent = colors.HexColor(theme.accent)
    team_name = TEAM_DISPLAY_NAMES[report.opponent]
    styles = _styles(accent)
    refs = {item.evidence_id: number for number, item in enumerate(report.evidence, start=1)}

    doc = BaseDocTemplate(
        buffer,
        pagesize=LETTER,
        leftMargin=_MARGIN,
        rightMargin=_MARGIN,
        topMargin=_TOP,
        bottomMargin=_BOTTOM,
        title=f"{team_name} Opponent Scouting Report",
        subject=f"{report.season} season, weeks {_week_span(report.weeks)}",
        author="Opponent Tendencies Analyst",
        creator="Opponent Tendencies Analyst",
    )
    cover_top = _PAGE_H - _BAND_H - 0.3 * inch
    doc.addPageTemplates(
        [
            PageTemplate(
                id="cover",
                frames=[
                    Frame(_MARGIN, _BOTTOM, _CONTENT_W, cover_top - _BOTTOM, id="cover", **_NO_PAD)
                ],
                onPage=_cover_page(report),
            ),
            PageTemplate(
                id="body",
                frames=[
                    Frame(
                        _MARGIN, _BOTTOM, _CONTENT_W, _PAGE_H - _TOP - _BOTTOM, id="body", **_NO_PAD
                    )
                ],
                onPage=_body_page(report, accent),
            ),
        ]
    )

    story: list[Flowable] = [NextPageTemplate("body")]
    story += _at_a_glance(report, styles, accent)
    story += _overview(report, styles, accent)
    story += _findings_section(
        "Key Tendencies", "From play-by-play statistics", report.tendencies, styles, accent, refs
    )
    story += _findings_section(
        "Reporting and Coach Context",
        "From beat reporting and coach quotes; context, not proof",
        report.observations,
        styles,
        accent,
        refs,
    )
    story += _synthesis(report, styles, accent)
    story += _statistics(report, styles, accent)
    story += _warnings(report, styles, accent)
    story += _evidence_appendix(report, styles, accent)

    doc.build(story, canvasmaker=_NumberedCanvas)
    return buffer.getvalue()


_NO_PAD: dict[str, Any] = {
    "leftPadding": 0,
    "rightPadding": 0,
    "topPadding": 0,
    "bottomPadding": 0,
}


# --- styles ----------------------------------------------------------------


def _styles(accent: colors.Color) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["Normal"]
    body = ParagraphStyle(
        "body", parent=base, fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=_INK
    )
    return {
        "body": body,
        "lead": ParagraphStyle("lead", parent=body, fontSize=10.5, leading=15.5),
        "kicker": ParagraphStyle(
            "kicker",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=_MUTED,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=17,
            textColor=accent,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=_INK,
            spaceBefore=6,
            spaceAfter=4,
            keepWithNext=1,
        ),
        "item": ParagraphStyle("item", parent=body, spaceAfter=1.5),
        "meta": ParagraphStyle("meta", parent=body, fontSize=7.8, leading=10.5, textColor=_MUTED),
        "num": ParagraphStyle(
            "num",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=13.5,
            textColor=accent,
            alignment=TA_RIGHT,
        ),
        "kpi": ParagraphStyle(
            "kpi",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=20,
            textColor=accent,
            alignment=TA_CENTER,
        ),
        "kpilabel": ParagraphStyle(
            "kpilabel",
            parent=body,
            fontSize=7.2,
            leading=9,
            textColor=_MUTED,
            alignment=TA_CENTER,
        ),
        "cell": ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11),
        "cellnum": ParagraphStyle(
            "cellnum", parent=body, fontSize=8.5, leading=11, alignment=TA_RIGHT
        ),
        "cellhead": ParagraphStyle(
            "cellhead",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=_MUTED,
        ),
        "cellheadnum": ParagraphStyle(
            "cellheadnum",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=_MUTED,
            alignment=TA_RIGHT,
        ),
        "tabletitle": ParagraphStyle(
            "tabletitle",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.white,
        ),
        "url": ParagraphStyle(
            "url",
            parent=body,
            fontSize=7.5,
            leading=10,
            textColor=_MUTED,
            wordWrap="CJK",
            alignment=TA_LEFT,
        ),
    }


# --- page furniture ------------------------------------------------------------


class _NumberedCanvas(Canvas):
    """Defer page output so the footer can print "Page X of Y"."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_pages: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_pages.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_pages)
        for state in self._saved_pages:
            self.__dict__.update(state)
            self.saveState()
            self.setFont("Helvetica", 7.5)
            self.setFillColor(_MUTED)
            self.drawRightString(
                _PAGE_W - _MARGIN, 0.45 * inch, f"Page {self._pageNumber} of {total}"
            )
            self.restoreState()
            super().showPage()
        super().save()


def _footer(canvas: Canvas, report: Report) -> None:
    canvas.setStrokeColor(_RULE)
    canvas.setLineWidth(0.6)
    canvas.line(_MARGIN, 0.62 * inch, _PAGE_W - _MARGIN, 0.62 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(_MUTED)
    generated = report.generated_at.strftime("%B %d, %Y")
    canvas.drawString(
        _MARGIN,
        0.45 * inch,
        _clean(f"Generated {generated} · Report {report.report_id[:12]}"),
    )


def _cover_page(report: Report) -> Callable[[Canvas, BaseDocTemplate], None]:
    theme = team_theme(report.opponent)
    band = colors.HexColor(theme.button)
    stripe = colors.HexColor(theme.rule)
    team_name = TEAM_DISPLAY_NAMES[report.opponent]
    games = len(report.games)
    subline = (
        f"{report.season} regular season · Weeks {_week_span(report.weeks)} · "
        f"{games} game{'s' if games != 1 else ''}"
    )

    def draw(canvas: Canvas, doc: BaseDocTemplate) -> None:
        canvas.saveState()
        bottom = _PAGE_H - _BAND_H
        canvas.setFillColor(band)
        canvas.rect(0, bottom, _PAGE_W, _BAND_H, stroke=0, fill=1)
        if stripe != band:
            canvas.setFillColor(stripe)
            canvas.rect(0, bottom, _PAGE_W, 4, stroke=0, fill=1)

        # Crest: helmet over a football on a white disc so team colors stay visible.
        radius = 0.56 * inch
        cx, cy = _MARGIN + radius, bottom + _BAND_H / 2
        canvas.setFillColor(colors.white)
        canvas.circle(cx, cy, radius, stroke=0, fill=1)
        helmet = _VectorGraphic(helmet_parts(report.opponent), HELMET_VIEWBOX, 0.68 * inch)
        ball = _VectorGraphic(football_parts(), FOOTBALL_VIEWBOX, 0.34 * inch)
        helmet.drawOn(canvas, cx - helmet.width / 2, cy - 0.12 * inch)
        ball.drawOn(canvas, cx - ball.width / 2, cy - 0.12 * inch - ball.height - 2)

        text_x = cx + radius + 0.28 * inch
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 8.5)
        canvas.drawString(text_x, cy + 0.36 * inch, "OPPONENT SCOUTING REPORT", charSpace=1.6)
        canvas.setFont("Helvetica-Bold", 26)
        canvas.drawString(text_x, cy - 0.06 * inch, _clean(team_name))
        canvas.setFont("Helvetica", 10.5)
        canvas.drawString(text_x, cy - 0.36 * inch, _clean(subline))

        canvas.setFont("Helvetica", 7.5)
        canvas.drawRightString(
            _PAGE_W - _MARGIN,
            _PAGE_H - 0.32 * inch,
            _clean(f"Generated {report.generated_at.strftime('%B %d, %Y')}"),
        )
        if report.is_partial:
            canvas.setFont("Helvetica-Bold", 7.5)
            canvas.drawRightString(_PAGE_W - _MARGIN, bottom + 0.2 * inch, "PARTIAL REPORT")
        _footer(canvas, report)
        canvas.restoreState()

    return draw


def _body_page(report: Report, accent: colors.Color) -> Callable[[Canvas, BaseDocTemplate], None]:
    left = f"{TEAM_DISPLAY_NAMES[report.opponent].upper()}  ·  OPPONENT SCOUTING REPORT"
    right = f"{report.season} · Weeks {_week_span(report.weeks)}"

    def draw(canvas: Canvas, doc: BaseDocTemplate) -> None:
        canvas.saveState()
        y = _PAGE_H - 0.5 * inch
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(accent)
        canvas.drawString(_MARGIN, y, _clean(left))
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(_MUTED)
        canvas.drawRightString(_PAGE_W - _MARGIN, y, _clean(right))
        canvas.setStrokeColor(accent)
        canvas.setLineWidth(1.2)
        canvas.line(_MARGIN, y - 6, _PAGE_W - _MARGIN, y - 6)
        _footer(canvas, report)
        canvas.restoreState()

    return draw


class _SectionHeading(Flowable):
    """Section title with a short accent bar and a hairline rule beneath it."""

    def __init__(self, title: str, style: ParagraphStyle, accent: colors.Color, note: str = ""):
        super().__init__()
        self._title = _clean(title)
        self._note = _clean(note)
        self._style = style
        self._accent = accent
        self.spaceBefore = 14
        self.spaceAfter = 8
        self.keepWithNext = True

    def wrap(self, avail_width: float, avail_height: float) -> tuple[float, float]:
        self.width = avail_width
        self.height = self._style.leading + 7
        return (self.width, self.height)

    def draw(self) -> None:
        canvas = self.canv
        baseline = 7 + (self._style.leading - self._style.fontSize) / 2 + 1
        canvas.setFillColor(self._style.textColor)
        canvas.setFont(self._style.fontName, self._style.fontSize)
        canvas.drawString(0, baseline, self._title)
        if self._note:
            canvas.setFont("Helvetica", 7.8)
            canvas.setFillColor(_MUTED)
            canvas.drawRightString(self.width, baseline, self._note)
        canvas.setStrokeColor(_RULE)
        canvas.setLineWidth(0.6)
        canvas.line(0, 0.5, self.width, 0.5)
        canvas.setStrokeColor(self._accent)
        canvas.setLineWidth(2.4)
        canvas.line(0, 1, 0.55 * inch, 1)


def _heading(
    title: str, accent: colors.Color, styles: dict[str, ParagraphStyle], note: str = ""
) -> Flowable:
    return _SectionHeading(title, styles["h1"], accent, note)


# --- text helpers ------------------------------------------------------------


def _clean(text: str) -> str:
    """Replace characters the built-in Helvetica (cp1252) cannot draw."""

    return text.encode("cp1252", "replace").decode("cp1252")


def _esc(text: str) -> str:
    return escape(_clean(text))


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(_esc(text), style)


def _rich(markup: str, style: ParagraphStyle) -> Paragraph:
    """Paragraph from markup the caller has already escaped."""

    return Paragraph(markup, style)


def _words(value: str) -> str:
    return value.replace("_", " ")


def _title_words(value: str) -> str:
    text = _words(value)
    return text[:1].upper() + text[1:]


def _muted(text: str, size: float = 7.8) -> str:
    return f'<font size="{size}" color="{_MUTED_HEX}">{text}</font>'


def _week_span(weeks: Sequence[int]) -> str:
    """Collapse sorted weeks into ranges: ``[1, 2, 3, 5]`` -> ``"1–3, 5"``."""

    parts: list[str] = []
    ordered = sorted(set(weeks))
    index = 0
    while index < len(ordered):
        end = index
        while end + 1 < len(ordered) and ordered[end + 1] == ordered[end] + 1:
            end += 1
        first, last = ordered[index], ordered[end]
        if last - first >= 2:
            parts.append(f"{first}–{last}")
        else:
            parts += [str(week) for week in ordered[index : end + 1]]
        index = end + 1
    return ", ".join(parts)


def _citations(ids: Sequence[str], refs: dict[str, int]) -> str:
    numbers = sorted(refs[item] for item in ids if item in refs)
    if not numbers:
        return "no evidence attached"
    return " ".join(f"[{number}]" for number in numbers)


def _tag(text: str, hex_color: str) -> str:
    return f'<font name="Helvetica-Bold" size="7" color="{hex_color}">{escape(text.upper())}</font>'


def _box(content: Flowable | list[Flowable], background: colors.Color, edge: colors.Color) -> Table:
    table = Table([[content]], colWidths=[_CONTENT_W])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), background),
                ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def _callout(title: str, text: str, styles: dict[str, ParagraphStyle]) -> Table:
    return _box(
        [_rich(f"<b>{_esc(title)}</b>", styles["item"]), _p(text, styles["body"])],
        _WARN_BG,
        _WARN_EDGE,
    )


# --- vector graphics -----------------------------------------------------------


class _VectorGraphic(Flowable):
    """Draw :class:`VectorPart` geometry (y-down view coordinates) on the canvas.

    The geometry is shared with the Streamlit SVG rendering, so both surfaces
    draw the same helmet and football shapes. Filling uses SVG's nonzero
    winding rule, which the helmet outline needs for its enclosed holes.
    """

    def __init__(
        self,
        parts: Sequence[VectorPart],
        viewbox: tuple[float, float],
        width: float,
    ) -> None:
        super().__init__()
        self._parts = tuple(parts)
        self._viewbox = viewbox
        self._width = width
        self._height = width * viewbox[1] / viewbox[0]
        self.width = width
        self.height = self._height

    def wrap(self, avail_width: float, avail_height: float) -> tuple[float, float]:
        return (self._width, self._height)

    def draw(self) -> None:
        canvas = self.canv
        scale = self._width / self._viewbox[0]
        canvas.saveState()
        for part in self._parts:
            path = canvas.beginPath()
            for op, coords in part.commands:
                points = [
                    value * scale if index % 2 == 0 else (self._viewbox[1] - value) * scale
                    for index, value in enumerate(coords)
                ]
                if op == "M":
                    path.moveTo(*points)
                elif op == "L":
                    path.lineTo(*points)
                elif op == "C":
                    path.curveTo(*points)
                elif op == "Z":
                    path.close()
            if part.fill is not None:
                canvas.setFillColor(colors.HexColor(part.fill))
            if part.stroke is not None:
                canvas.setStrokeColor(colors.HexColor(part.stroke))
                canvas.setLineWidth(part.stroke_width * scale)
                canvas.setLineCap(1)
                canvas.setLineJoin(1)
            canvas.drawPath(
                path,
                stroke=part.stroke is not None,
                fill=part.fill is not None,
                fillMode=FILL_NON_ZERO,
            )
        canvas.restoreState()


# --- page one --------------------------------------------------------------------


def _at_a_glance(
    report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color
) -> list[Flowable]:
    usage = report.data_used
    figures: list[tuple[str, int]] = [
        ("Games", usage.games),
        ("Play-by-play records", usage.plays),
        ("Media items", usage.media_items),
        ("Coach quotes", usage.quotes),
        ("Sources", len(usage.source_ids)),
    ]
    scrimmage = analyzed_scrimmage_plays(report)
    if scrimmage is not None:
        figures.insert(2, ("Scrimmage plays analyzed", scrimmage))
    width = _CONTENT_W / len(figures)
    grid = Table(
        [
            [_p(f"{value:,}", styles["kpi"]) for _, value in figures],
            [_p(label, styles["kpilabel"]) for label, _ in figures],
        ],
        colWidths=[width] * len(figures),
    )
    grid.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _BAND),
                ("LINEABOVE", (0, 0), (-1, 0), 2, accent),
                ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
                ("TOPPADDING", (0, 1), (-1, 1), 2),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ]
        )
    )
    flow: list[Flowable] = [grid]
    if report.is_partial:
        names = ", ".join(agent_label(agent) for agent in report.unavailable_sections)
        flow += [
            Spacer(1, 8),
            _callout(
                "Partial report",
                f"{names} unavailable. Statistics and the completed sections are shown; "
                "review the warnings before relying on it.",
                styles,
            ),
        ]
    return flow


def _overview(
    report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color
) -> list[Flowable]:
    flow: list[Flowable] = [
        _heading("Executive Summary", accent, styles),
        _p(report.overview, styles["lead"]),
    ]
    if report.weak_evidence:
        counts: dict[str, int] = {}
        for item in report.weak_evidence:
            counts[item.topic] = counts.get(item.topic, 0) + 1
        topics = " · ".join(
            f"{topic} (×{count})" if count > 1 else topic for topic, count in counts.items()
        )
        total = len(report.weak_evidence)
        flow += [
            Spacer(1, 8),
            _callout(
                f"Human review recommended: {total} weakly supported item"
                f"{'s' if total != 1 else ''}",
                topics,
                styles,
            ),
        ]
    return flow


# --- findings --------------------------------------------------------------------


def _finding_meta(finding: AgentFinding, refs: dict[str, int]) -> str:
    bits = [_tag(f"{finding.confidence.value} confidence", _CONFIDENCE_COLORS[finding.confidence])]
    if isinstance(finding, Tendency):
        bits.append(escape(_title_words(finding.category.value)))
        if finding.direction in _DIRECTION_LABELS:
            bits.append(_DIRECTION_LABELS[finding.direction])
    elif isinstance(finding, Observation):
        bits.append(escape(_title_words(finding.category.value)))
        if finding.treat_as_context:
            bits.append("<i>coach context, not proof</i>")
    bits.append(f"Weeks {_week_span(finding.weeks)}")
    bits.append(f"Evidence {escape(_citations(finding.evidence_ids, refs))}")
    return _muted("  ·  ".join(bits))


def _findings_section(
    title: str,
    note: str,
    findings: Sequence[AgentFinding],
    styles: dict[str, ParagraphStyle],
    accent: colors.Color,
    refs: dict[str, int],
) -> list[Flowable]:
    if not findings:
        return []
    rows = [
        [
            _p(f"{number}", styles["num"]),
            [
                _p(finding.statement, styles["item"]),
                _rich(_finding_meta(finding, refs), styles["meta"]),
            ],
        ]
        for number, finding in enumerate(findings, start=1)
    ]
    return [_heading(title, accent, styles, note), *_numbered_rows(rows)]


def _numbered_rows(rows: list[list[Any]]) -> list[Flowable]:
    """One small table per item so a section heading only binds its first item."""

    flow: list[Flowable] = []
    for index, row in enumerate(rows):
        table = Table([row], colWidths=[0.32 * inch, _CONTENT_W - 0.32 * inch])
        style: list[tuple[Any, ...]] = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (0, -1), 0),
            ("RIGHTPADDING", (0, 0), (0, -1), 8),
            ("LEFTPADDING", (1, 0), (1, -1), 2),
            ("RIGHTPADDING", (1, 0), (1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        if index < len(rows) - 1:
            style.append(("LINEBELOW", (0, 0), (-1, -1), 0.5, _RULE))
        table.setStyle(TableStyle(style))
        flow.append(table)
    return flow


def _synthesis(
    report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color
) -> list[Flowable]:
    flow: list[Flowable] = []
    if report.agreements:
        rows = [
            [
                _p(f"{number}", styles["num"]),
                [
                    _rich(f"<b>{_esc(item.topic)}.</b> {_esc(item.statement)}", styles["item"]),
                    _rich(
                        _muted(
                            "Supported by " + escape(", ".join(agent_label(a) for a in item.agents))
                        ),
                        styles["meta"],
                    ),
                ],
            ]
            for number, item in enumerate(report.agreements, start=1)
        ]
        flow += [_heading("Where Sources Agree", accent, styles), *_numbered_rows(rows)]
    if report.conflicts:
        flow.append(_heading("Where Sources Conflict", accent, styles))
        flow += [_conflict(item, styles, accent) for item in report.conflicts]
    if report.gaps:
        rows = [
            [
                _p(f"{number}", styles["num"]),
                [
                    _rich(f"<b>{_esc(item.topic)}.</b> {_esc(item.description)}", styles["item"]),
                    _rich(_muted(escape(_title_words(item.reason.value))), styles["meta"]),
                ],
            ]
            for number, item in enumerate(report.gaps, start=1)
        ]
        flow += [_heading("Gaps in Coverage", accent, styles), *_numbered_rows(rows)]
    return flow


def _conflict(item: Conflict, styles: dict[str, ParagraphStyle], accent: colors.Color) -> Flowable:
    label_w = 1.15 * inch
    rows: list[list[Any]] = [
        [_rich(f"<b>{_esc(item.topic)}.</b> {_esc(item.description)}", styles["item"]), ""]
    ]
    for pos in item.positions:
        rows.append(
            [
                _rich(f"<b>{_esc(agent_label(pos.agent))}</b>", styles["cell"]),
                _p(pos.statement, styles["cell"]),
            ]
        )
    rows.append(
        [
            _rich("<b>Resolution</b>", styles["cell"]),
            _rich(
                _esc(item.resolution) if item.resolution else "<i>Unresolved</i>",
                styles["cell"],
            ),
        ]
    )
    table = Table(rows, colWidths=[label_w, _CONTENT_W - label_w])
    table.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (-1, 0)),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 1), (-1, -1), _BAND),
                ("LINEBEFORE", (0, 1), (0, -1), 2, accent),
                ("LINEBELOW", (0, 1), (-1, -2), 0.5, colors.white),
                ("LEFTPADDING", (0, 0), (-1, 0), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return KeepTogether([table, Spacer(1, 8)])


# --- statistics ------------------------------------------------------------------


def _statistics(
    report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color
) -> list[Flowable]:
    if not report.stat_tables and not report.games:
        return []
    flow: list[Flowable] = [
        CondPageBreak(3 * inch),
        _heading("Games Analyzed", accent, styles),
        _games_table(report, styles, accent),
    ]
    if not report.stat_tables:
        return flow
    intro: list[Flowable] = [
        _heading("Statistics", accent, styles, "Computed deterministically from play-by-play data"),
        _p(
            "Rows below the minimum sample size are greyed out and marked as suppressed.",
            styles["meta"],
        ),
        Spacer(1, 2),
    ]
    groups: dict[str, list[StatTable]] = {}
    for table in report.stat_tables:
        groups.setdefault(table.metric.value, []).append(table)
    for index, (metric, tables) in enumerate(groups.items()):
        block = [_p(_title_words(metric), styles["h2"]), _metric_grid(tables, styles, accent)]
        flow.append(KeepTogether(intro + block if index == 0 else block))
    return flow


def _games_table(report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color) -> Table:
    header = ["Week", "Date", "Opponent", "Result", "Venue"]
    rows: list[list[Paragraph]] = [[_p(name, styles["cellhead"]) for name in header]]
    for game in report.games:
        rows.append(
            [
                _p(str(game.week), styles["cell"]),
                _p(game.game_date.strftime("%b %d, %Y"), styles["cell"]),
                _p(_matchup(game, report.opponent), styles["cell"]),
                _rich(_result(game, report.opponent), styles["cell"]),
                _p(game.venue or "", styles["cell"]),
            ]
        )
    widths = [0.55, 1.05, 2.1, 1.1]
    widths.append(_CONTENT_W / inch - sum(widths))
    table = Table(rows, colWidths=[w * inch for w in widths], repeatRows=1)
    style: list[tuple[Any, ...]] = [
        ("LINEBELOW", (0, 0), (-1, 0), 1, accent),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, _RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (0, -1), 2),
    ]
    style += [("BACKGROUND", (0, i), (-1, i), _BAND) for i in range(2, len(rows), 2)]
    table.setStyle(TableStyle(style))
    return table


def _matchup(game: Game, team: Team) -> str:
    other = game.opponent_of(team)
    prefix = "vs" if game.home_team is team or game.neutral_site else "@"
    return f"{prefix} {TEAM_DISPLAY_NAMES[other]}"


def _result(game: Game, team: Team) -> str:
    if game.home_score is None or game.away_score is None:
        return _muted("Not final", 8.5)
    ours, theirs = (
        (game.home_score, game.away_score)
        if game.home_team is team
        else (game.away_score, game.home_score)
    )
    if ours > theirs:
        outcome, color = "W", _CONFIDENCE_COLORS[Confidence.HIGH]
    elif ours < theirs:
        outcome, color = "L", _CONFIDENCE_COLORS[Confidence.LOW]
    else:
        outcome, color = "T", _MUTED_HEX
    return f'<font name="Helvetica-Bold" color="{color}">{outcome}</font> {ours}–{theirs}'


_STAT_COLUMNS = 3


def _metric_grid(
    tables: Sequence[StatTable],
    styles: dict[str, ParagraphStyle],
    accent: colors.Color,
) -> Table:
    """Lay one metric's tables out in balanced columns.

    Tables are assigned largest-first to the shortest column (by row count) so
    the grid stays compact; each column then lists its tables in report order.
    """

    column_w = (_CONTENT_W - _GUTTER * (_STAT_COLUMNS - 1)) / _STAT_COLUMNS
    split_keys = [(table.dimension, table.dimension_value) for table in tables]
    assigned: list[list[int]] = [[] for _ in range(_STAT_COLUMNS)]
    heights = [0] * _STAT_COLUMNS
    by_size = sorted(range(len(tables)), key=lambda i: -len(tables[i].rows))
    for index in by_size:
        side = heights.index(min(heights))
        assigned[side].append(index)
        heights[side] += len(tables[index].rows) + 3
    cells: list[Any] = []
    widths: list[float] = []
    for side, indexes in enumerate(assigned):
        column: list[Flowable] = []
        for index in sorted(indexes):
            table = tables[index]
            unique = split_keys.count((table.dimension, table.dimension_value)) == 1
            column += [*_stat_table(table, styles, accent, column_w, unique), Spacer(1, 9)]
        if side:
            cells.append("")
            widths.append(_GUTTER)
        cells.append(column)
        widths.append(column_w)
    grid = Table([cells], colWidths=widths)
    grid.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    return grid


def _split_title(table: StatTable, unique: bool) -> str:
    label = _SPLIT_LABELS.get(table.dimension) if unique else None
    if label is None:
        return table.title
    if table.dimension_value:
        return f"{label}: {table.dimension_value}"
    return label


def _stat_table(
    table: StatTable,
    styles: dict[str, ParagraphStyle],
    accent: colors.Color,
    width: float,
    unique: bool,
) -> list[Flowable]:
    """Return the table plus any notes; callers place them in a non-splitting cell."""

    title = _rich(
        f"{_esc(_split_title(table, unique))}"
        f'<font name="Helvetica" size="7.5">  n = {table.n_plays:,}</font>',
        styles["tabletitle"],
    )
    rows: list[list[Any]] = [
        [title, "", ""],
        [
            _p("Split", styles["cellhead"]),
            _p("Value", styles["cellheadnum"]),
            _p("Plays", styles["cellheadnum"]),
        ],
    ]
    flagged: list[int] = []
    for row in table.rows:
        row_note = "; ".join(row.notes) or ("suppressed: small sample" if row.suppressed else "")
        label = _esc(row.label)
        if row_note:
            label += "<br/>" + _muted(_esc(row_note), 7)
        if row.suppressed:
            flagged.append(len(rows))
        rows.append(
            [
                _rich(label, styles["cell"]),
                _p(format_stat_value(row), styles["cellnum"]),
                _p(f"{row.n:,}", styles["cellnum"]),
            ]
        )
    value_w, n_w = 0.58 * inch, 0.42 * inch
    grid = Table(rows, colWidths=[width - value_w - n_w, value_w, n_w])
    style: list[tuple[Any, ...]] = [
        ("SPAN", (0, 0), (-1, 0)),
        ("BACKGROUND", (0, 0), (-1, 0), accent),
        ("LINEBELOW", (0, 1), (-1, 1), 0.8, _INK),
        ("LINEBELOW", (0, 2), (-1, -1), 0.4, _RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, 0), 4),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
    ]
    style += [("TEXTCOLOR", (0, i), (-1, i), _MUTED) for i in flagged]
    style += [("BACKGROUND", (0, i), (-1, i), _BAND) for i in range(3, len(rows), 2)]
    grid.setStyle(TableStyle(style))

    notes: list[str] = []
    if table.suppressed:
        notes.append("Suppressed: below the minimum sample size.")
    notes += table.notes
    if not notes:
        return [grid]
    return [grid, Spacer(1, 2), *[_p(note, styles["meta"]) for note in notes]]


# --- warnings and appendix -------------------------------------------------------


def _warnings(
    report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color
) -> list[Flowable]:
    flow: list[Flowable] = []
    if report.warnings:
        review = sum(1 for issue in report.warnings if issue.requires_human_review)
        note = f"{review} require human review" if review else ""
        flow.append(_heading("Validation Warnings", accent, styles, note))
        rows: list[list[Any]] = [
            [
                _p("Severity", styles["cellhead"]),
                _p("Finding", styles["cellhead"]),
                _p("Review", styles["cellhead"]),
            ]
        ]
        for issue in report.warnings:
            rows.append(
                [
                    _rich(
                        _tag(issue.severity.value, _SEVERITY_COLORS[issue.severity]), styles["cell"]
                    ),
                    [
                        _p(issue.message, styles["cell"]),
                        _rich(_muted(escape(issue.code), 7), styles["cell"]),
                    ],
                    _rich(
                        "<b>Required</b>" if issue.requires_human_review else _muted("–", 8.5),
                        styles["cell"],
                    ),
                ]
            )
        table = Table(
            rows,
            colWidths=[0.8 * inch, _CONTENT_W - 1.6 * inch, 0.8 * inch],
            repeatRows=1,
        )
        table.setStyle(
            TableStyle(
                [
                    ("LINEBELOW", (0, 0), (-1, 0), 1, accent),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.4, _RULE),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (0, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        flow.append(table)
    unavailable = [output for output in report.agent_outputs if not output.is_available]
    if unavailable:
        flow.append(_heading("Unavailable Sections", accent, styles))
        for output in unavailable:
            parts: list[Flowable] = [
                _rich(f"<b>{_esc(agent_label(output.agent))}</b>", styles["item"])
            ]
            parts += [_p(line, styles["body"]) for line in output.limitations]
            flow += [_box(parts, _BAND, _RULE), Spacer(1, 6)]
    return flow


def _evidence_appendix(
    report: Report, styles: dict[str, ParagraphStyle], accent: colors.Color
) -> list[Flowable]:
    if not report.evidence and not report.data_used.source_ids:
        return []
    flow: list[Flowable] = [
        PageBreak(),
        _heading(
            "Evidence Appendix",
            accent,
            styles,
            "Numbers match the bracketed citations in the report body",
        ),
    ]
    if report.data_used.source_ids:
        flow += [
            _rich(
                "<b>Media sources consulted:</b> " + _esc(", ".join(report.data_used.source_ids)),
                styles["body"],
            ),
            Spacer(1, 8),
        ]
    if report.evidence:
        rows: list[list[Any]] = [
            [
                _p("#", styles["cellheadnum"]),
                _p("Source", styles["cellhead"]),
                _p("Type", styles["cellhead"]),
            ]
        ]
        rows += [
            _evidence_row(number, item, styles) for number, item in enumerate(report.evidence, 1)
        ]
        table = Table(
            rows,
            colWidths=[0.4 * inch, _CONTENT_W - 1.15 * inch, 0.75 * inch],
            repeatRows=1,
        )
        style: list[tuple[Any, ...]] = [
            ("LINEBELOW", (0, 0), (-1, 0), 1, accent),
            ("LINEBELOW", (0, 1), (-1, -1), 0.4, _RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (0, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        style += [("BACKGROUND", (0, i), (-1, i), _BAND) for i in range(2, len(rows), 2)]
        table.setStyle(TableStyle(style))
        flow.append(table)
    return flow


def _evidence_row(number: int, item: EvidenceRef, styles: dict[str, ParagraphStyle]) -> list[Any]:
    label = item.label if item.kind.value != "stat" else _words(item.label)
    source: list[Paragraph] = [_p(label, styles["cell"])]
    if item.source_url is not None:
        url = str(item.source_url)
        source.append(
            _rich(
                f'<a href={quoteattr(url)} color="{_MUTED_HEX}">{_esc(url)}</a>',
                styles["url"],
            )
        )
    return [
        _rich(f"<b>{number}</b>", styles["cellnum"]),
        source,
        _p(_title_words(item.kind.value), styles["cell"]),
    ]
