"""VisionX AI visual tokens, navigation and shared presentation."""
from __future__ import annotations

import base64
from collections.abc import Sequence
import html
from pathlib import Path
from typing import Literal

import plotly.graph_objects as go
import streamlit as st

StatusTone = Literal["ok", "warn", "info", "danger", "muted"]

TOKENS = {
    "bg_primary": "#0E1416", "bg_secondary": "#171D1E", "bg_card": "#1B2122",
    "bg_elevated": "#252B2D", "bg_lowest": "#090F11",
    "accent_primary": "#4CD7F6", "accent_secondary": "#06B6D4",
    "success": "#34D399", "warning": "#FBBF24", "danger": "#FFB4AB",
    "text_primary": "#DEE3E6", "text_secondary": "#BCC9CD", "muted": "#869397",
    "border": "#3D494C",
}

_VARIABLES = "".join(f"--{key}:{value};" for key, value in TOKENS.items())
_CUSTOM_CSS = "<style>:root{" + _VARIABLES + "}" + Path(__file__).with_name(
    "visionx.css"
).read_text(encoding="utf-8") + "</style>"


def inject_custom_css() -> None:
    """Inject VisionX AI design-system styles."""
    st.html(_CUSTOM_CSS)


def status_badge_html(text: str, *, tone: StatusTone = "info") -> str:
    """Return escaped HTML for a dot-indicator status badge."""
    return (
        f'<span class="vx-badge vx-badge-{tone}">'
        f'<span class="vx-dot"></span>{html.escape(text)}</span>'
    )


def render_brand() -> None:
    st.html('<div class="vx-brand">VisionX AI</div>', width="content")


def render_nav_status(slot, webcam: bool) -> None:
    model = html.escape(st.session_state.get("visionx_selected_model") or "No weights")
    size = st.session_state.get("visionx_imgsz", 640)
    ctx = st.session_state.get("visionx_browser_stream") if webcam else None
    if ctx and ctx.state.playing:
        badge = status_badge_html("Connected", tone="ok")
    elif ctx and ctx.state.signalling:
        badge = status_badge_html("Connecting", tone="warn")
    else:
        badge = status_badge_html("Disconnected", tone="muted")
    slot.markdown(
        f'<div class="vx-meta"><span class="vx-model" title="{model}">{model} · {size}px</span>'
        f'{badge}</div>', unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    *,
    badges: Sequence[tuple[str, StatusTone]] = (),
) -> None:
    """Render a consistent top header with optional status badges."""
    badges_html = "".join(status_badge_html(text, tone=tone) for text, tone in badges)
    right = f'<div class="vx-header-badges">{badges_html}</div>' if badges_html else ""
    st.markdown(
        f"""
        <div class="vx-header">
            <div>
                <h1>{html.escape(title)}</h1>
                <p>{html.escape(subtitle)}</p>
            </div>
            {right}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: Sequence[tuple[str, str, str]]) -> None:
    """Render responsive KPI cards from ``(label, value, detail)`` tuples."""
    items_html = []
    for label, value, detail in cards:
        detail_html = (
            f'<div class="vx-kpi-detail">{html.escape(detail)}</div>' if detail else ""
        )
        items_html.append(
            f"""
            <div class="vx-kpi-card">
                <div class="vx-kpi-label">{html.escape(label)}</div>
                <div class="vx-kpi-value">{html.escape(value)}</div>
                {detail_html}
            </div>
            """.strip()
        )
    st.markdown(
        f'<div class="vx-kpi-grid">{"".join(items_html)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a clean empty-state container with no simulated data."""
    st.markdown(
        f"""
        <div class="vx-empty">
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_object_cards_grid(cards: Sequence[object]) -> None:
    """Render responsive detected/tracked object cards with cropped JPEG thumbnails."""
    if not cards:
        render_empty_state(
            "No detected objects yet",
            "Crops appear when ByteTrack confirms a detection.",
        )
        return

    card_fragments: list[str] = []
    for card in cards:
        class_title = str(getattr(card, "class_name", "object")).replace("_", " ").title()
        track_id = getattr(card, "track_id", None)
        title = f"{class_title} #{track_id}" if track_id is not None else class_title
        conf = float(getattr(card, "confidence", 0.0))
        status = str(getattr(card, "status", "Active"))
        first_seen = str(getattr(card, "first_seen_ts", "—"))
        last_seen = str(getattr(card, "last_seen_ts", "—"))
        bbox = getattr(card, "bbox", [])
        thumb = getattr(card, "thumbnail_jpeg", None)

        tone: StatusTone = "ok" if status == "Active" else "muted"
        if thumb:
            b64 = base64.b64encode(thumb).decode("ascii")
            thumb_html = (
                f'<img src="data:image/jpeg;base64,{b64}" alt="{html.escape(title)}" />'
            )
        else:
            thumb_html = '<span class="vx-no-crop">No crop</span>'

        bbox_str = f"[{', '.join(str(v) for v in bbox)}]" if len(bbox) == 4 else "—"
        card_fragments.append(
            f"""
            <div class="vx-obj-card">
                <div class="vx-obj-thumb-wrap">{thumb_html}</div>
                <div class="vx-obj-body">
                    <div class="vx-obj-head">
                        <span class="vx-obj-title">{html.escape(title)}</span>
                        {status_badge_html(status, tone=tone)}
                    </div>
                    <div class="vx-obj-meta">
                        Confidence: <strong>{conf * 100:.0f}%</strong><br/>
                        First seen: {html.escape(first_seen)}<br/>Last seen: {html.escape(last_seen)}<br/>
                        Box: {html.escape(bbox_str)}
                    </div>
                </div>
            </div>
            """.strip()
        )

    st.markdown(
        f'<div class="vx-obj-grid">{"".join(card_fragments)}</div>',
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, *, height: int = 330) -> go.Figure:
    """Apply VisionX AI design-system dark styling to any Plotly figure."""
    fig.update_layout(
        height=height,
        template="plotly_dark",
        colorway=[TOKENS["accent_primary"], TOKENS["warning"], TOKENS["success"]],
        paper_bgcolor=TOKENS["bg_card"],
        plot_bgcolor=TOKENS["bg_primary"],
        margin={"l": 42, "r": 20, "t": 46, "b": 42},
        font={
            "family": "Instrument Sans, Segoe UI, sans-serif",
            "color": TOKENS["text_primary"],
            "size": 12,
        },
        title={"font": {"size": 14, "color": TOKENS["text_primary"]}},
        xaxis={"gridcolor": TOKENS["bg_elevated"], "zerolinecolor": TOKENS["border"]},
        yaxis={"gridcolor": TOKENS["bg_elevated"], "zerolinecolor": TOKENS["border"]},
    )
    fig.update_traces(marker_color=TOKENS["accent_primary"], selector={"type": "bar"})
    fig.update_traces(marker_color=TOKENS["accent_primary"], selector={"type": "histogram"})
    fig.update_traces(line_color=TOKENS["accent_primary"], selector={"type": "scatter"})
    return fig
