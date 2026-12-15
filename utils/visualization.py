"""Reusable futuristic dark-HUD Matplotlib & Seaborn visualization helpers."""

from __future__ import annotations

import html
import math
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.ticker import MaxNLocator
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

HUD_BG = "#061a28"
HUD_AX = "#082032"
HUD_TEXT = "#e0f7fa"
HUD_GRID = "#164e63"


def _style_ax(ax) -> None:
    """Apply consistent futuristic dark-HUD styling to a Matplotlib axis."""
    ax.set_facecolor(HUD_AX)
    ax.tick_params(colors=HUD_TEXT, labelsize=9)
    ax.xaxis.label.set_color(HUD_TEXT)
    ax.yaxis.label.set_color(HUD_TEXT)
    ax.title.set_color("#00f5d4")
    for spine in ax.spines.values():
        spine.set_color("#155e75")
        spine.set_linewidth(0.8)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color=HUD_GRID)


def plot_frequency_chart(
    items: list[tuple[str, int]],
    title: str,
    xlabel: str = "Frequency",
    palette: str = "crest",
):
    """Create a futuristic horizontal Seaborn bar chart for word/n-gram frequencies."""
    fig, ax = plt.subplots(figsize=(7, max(3.2, len(items) * 0.44)), facecolor=HUD_BG)
    if not items:
        ax.set_facecolor(HUD_AX)
        ax.text(0.5, 0.5, "No tokens available", ha="center", va="center", color=HUD_TEXT, fontsize=11)
        ax.axis("off")
        return fig

    labels = [x[0] for x in items]
    counts = [x[1] for x in items]
    sns.barplot(x=counts, y=labels, hue=labels, palette=palette, legend=False, ax=ax)
    _style_ax(ax)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("")
    for idx, val in enumerate(counts):
        ax.text(val + max(counts) * 0.03, idx, str(val), va="center", color="#00f5d4", fontsize=10, fontweight="bold")
    ax.set_xlim(0, max(counts) * 1.18)
    plt.tight_layout()
    return fig


NER_COLORS: dict[str, str] = {
    "PER": "#a78bfa",    # Violet
    "ORG": "#00f5d4",    # Cyan
    "LOC": "#34d399",    # Emerald
    "MISC": "#fbbf24",   # Amber
    "DATE": "#38bdf8",   # Sky Blue
    "MONEY": "#ff6b8b",  # Coral
}


def render_ner_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render inline color-coded entity badges over the original text."""
    if not entities:
        return (
            "<div style='padding:14px; border-radius:8px; background:#061a28; "
            "border:1px solid rgba(0,245,212,0.25); line-height:1.8;'>"
            f"{html.escape(text)}</div>"
        )

    sorted_ents = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    parts: list[str] = []
    cursor = 0
    for ent in sorted_ents:
        start, end = ent["start"], ent["end"]
        if start < cursor:
            continue
        parts.append(html.escape(text[cursor:start]))
        label = ent["Label"]
        color = NER_COLORS.get(label, "#94a3b8")
        word = html.escape(text[start:end])
        badge = (
            f"<span style='background:{color}22; border:1px solid {color}; "
            f"border-radius:6px; padding:2px 7px; margin:0 2px; color:#e0f7fa; font-weight:600;'>"
            f"{word} <sup style='color:{color}; font-size:10px; font-weight:800;'>{label}</sup>"
            f"</span>"
        )
        parts.append(badge)
        cursor = end
    parts.append(html.escape(text[cursor:]))

    return (
        "<div style='padding:16px; border-radius:10px; background:#061a28; "
        "border:1px solid rgba(0,245,212,0.3); line-height:2.0; font-size:15px;'>"
        + "".join(parts)
        + "</div>"
    )


def plot_ner_distribution(df: pd.DataFrame):
    """Plot entity counts by category in futuristic HUD style."""
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=HUD_BG)
    counts = df["Label"].value_counts()
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [NER_COLORS.get(lbl, "#38bdf8") for lbl in labels]

    ax.bar(labels, values, color=colors, width=0.55, edgecolor=HUD_BG, linewidth=1.2)
    _style_ax(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=HUD_GRID)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("ENTITY CATEGORY DISTRIBUTION", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Count", fontsize=10)
    for idx, val in enumerate(values):
        ax.text(idx, val + max(values) * 0.04, str(val), ha="center", color="#00f5d4", fontweight="bold")
    ax.set_ylim(0, max(values) * 1.2)
    plt.tight_layout()
    return fig


def plot_similarity_heatmap(sentences: list[str], sim_matrix):
    """Plot a futuristic dark-HUD cosine similarity heatmap across sentences."""
    short_labels = [f"S{i+1}: {s[:24]}..." if len(s) > 24 else f"S{i+1}: {s}" for i, s in enumerate(sentences)]
    fig, ax = plt.subplots(figsize=(7.5, max(4.2, len(sentences) * 0.75)), facecolor=HUD_BG)
    sns.heatmap(
        sim_matrix,
        annot=True,
        fmt=".2f",
        cmap="mako",
        vmin=0.0,
        vmax=1.0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=1.0,
        linecolor=HUD_BG,
        cbar_kws={"label": "Cosine Similarity"},
        ax=ax,
    )
    ax.set_title("SEMANTIC COSINE SIMILARITY MATRIX", color="#00f5d4", fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=HUD_TEXT, labelsize=9)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(HUD_TEXT)
    cbar.ax.tick_params(colors=HUD_TEXT)
    plt.tight_layout()
    return fig


def render_qa_highlight(context: str, start: int, end: int) -> str:
    """Highlight the extracted answer span inside the supporting context."""
    before = html.escape(context[:start])
    answer = html.escape(context[start:end])
    after = html.escape(context[end:])
    return (
        "<div style='padding:16px; border-radius:10px; background:#061a28; "
        "border:1px solid rgba(0,245,212,0.3); line-height:1.9; font-size:15px; color:#e0f7fa;'>"
        f"{before}<mark style='background:#00f5d4; color:#03131e; padding:2px 7px; "
        f"border-radius:5px; font-weight:800;'>{answer}</mark>{after}</div>"
    )


def plot_cosine_vector_diagram(cos_sim: float, lex_sim: float):
    """Plot a futuristic 2D Cosine Vector Angle Diagram + Semantic vs Lexical bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor=HUD_BG)

    # Left: 2D Geometric Cosine Angle Diagram
    ax0 = axes[0]
    ax0.set_facecolor(HUD_AX)
    clamped = max(-1.0, min(1.0, float(cos_sim)))
    theta_rad = math.acos(clamped)
    theta_deg = math.degrees(theta_rad)

    base_deg = 12.0
    base_rad = math.radians(base_deg)
    b_rad = base_rad + theta_rad

    # Draw subtle unit circle & axes
    circle = plt.Circle((0, 0), 1.0, color="#155e75", fill=False, linestyle="--", linewidth=1.1, alpha=0.6)
    ax0.add_patch(circle)
    ax0.axhline(0, color="#164e63", linewidth=0.8, alpha=0.6)
    ax0.axvline(0, color="#164e63", linewidth=0.8, alpha=0.6)

    # Vector A (Cyan) & Vector B (Coral)
    ax0.annotate(
        "",
        xy=(math.cos(base_rad), math.sin(base_rad)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.06,head_length=0.1", color="#00f5d4", lw=2.8),
    )
    ax0.annotate(
        "",
        xy=(math.cos(b_rad), math.sin(b_rad)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.06,head_length=0.1", color="#ff6b8b", lw=2.8),
    )

    # Angle Arc
    arc = Arc((0, 0), 0.55, 0.55, angle=0, theta1=base_deg, theta2=base_deg + theta_deg, color="#fbbf24", lw=2.0)
    ax0.add_patch(arc)

    mid_rad = base_rad + theta_rad / 2
    ax0.text(
        0.38 * math.cos(mid_rad),
        0.38 * math.sin(mid_rad),
        f"θ={theta_deg:.1f}°",
        color="#fbbf24",
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax0.text(
        1.12 * math.cos(base_rad),
        1.12 * math.sin(base_rad),
        "Vec A",
        color="#00f5d4",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax0.text(
        1.12 * math.cos(b_rad),
        1.12 * math.sin(b_rad),
        "Vec B",
        color="#ff6b8b",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
    )

    ax0.set_xlim(-1.28, 1.32)
    ax0.set_ylim(-0.35, 1.32)
    ax0.set_aspect("equal")
    ax0.set_xticks([])
    ax0.set_yticks([])
    for spine in ax0.spines.values():
        spine.set_color("#155e75")
    ax0.set_title(f"COSINE VECTOR ANGLE (cos θ = {cos_sim:.2f})", color="#00f5d4", fontsize=11, fontweight="bold", pad=10)

    # Right: Semantic vs Lexical Bar Comparison
    ax1 = axes[1]
    labels = ["Semantic\n(BERT Cosine)", "Lexical\n(Word Overlap)"]
    vals = [max(0.0, cos_sim) * 100, max(0.0, lex_sim) * 100]
    bars = ax1.bar(labels, vals, color=["#00f5d4", "#a78bfa"], width=0.48, edgecolor=HUD_BG)
    _style_ax(ax1)
    ax1.grid(axis="x", visible=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HUD_GRID)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Similarity (%)", fontsize=10)
    ax1.set_title("SEMANTIC VS LEXICAL SCORE", color="#00f5d4", fontsize=11, fontweight="bold", pad=10)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val:.1f}%", ha="center", color=HUD_TEXT, fontweight="bold")

    plt.tight_layout()
    return fig


def generate_wordcloud_figure(text: str, background_color: str = HUD_BG):
    """Generate a futuristic WordCloud Matplotlib figure from cleaned text."""
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=HUD_BG)
    if not text or not text.strip():
        ax.set_facecolor(HUD_AX)
        ax.text(0.5, 0.5, "Not enough words for WordCloud", ha="center", va="center", color=HUD_TEXT, fontsize=11)
        ax.axis("off")
        return fig

    wc = WordCloud(
        width=900,
        height=420,
        background_color=background_color,
        colormap="cool",
        max_words=100,
    ).generate(text)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout()
    return fig


NER_COLORS: dict[str, str] = {
    "PER": "#a78bfa",    # Violet
    "ORG": "#00f5d4",    # Cyan
    "LOC": "#34d399",    # Emerald
    "MISC": "#fbbf24",   # Amber
    "DATE": "#38bdf8",   # Sky Blue
    "MONEY": "#ff6b8b",  # Coral
}


def render_ner_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render inline color-coded entity badges over the original text."""
    if not entities:
        return (
            "<div style='padding:14px; border-radius:8px; background:#061a28; "
            "border:1px solid rgba(0,245,212,0.25); line-height:1.8;'>"
            f"{html.escape(text)}</div>"
        )

    sorted_ents = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    parts: list[str] = []
    cursor = 0
    for ent in sorted_ents:
        start, end = ent["start"], ent["end"]
        if start < cursor:
            continue
        parts.append(html.escape(text[cursor:start]))
        label = ent["Label"]
        color = NER_COLORS.get(label, "#94a3b8")
        word = html.escape(text[start:end])
        badge = (
            f"<span style='background:{color}22; border:1px solid {color}; "
            f"border-radius:6px; padding:2px 7px; margin:0 2px; color:#e0f7fa; font-weight:600;'>"
            f"{word} <sup style='color:{color}; font-size:10px; font-weight:800;'>{label}</sup>"
            f"</span>"
        )
        parts.append(badge)
        cursor = end
    parts.append(html.escape(text[cursor:]))

    return (
        "<div style='padding:16px; border-radius:10px; background:#061a28; "
        "border:1px solid rgba(0,245,212,0.3); line-height:2.0; font-size:15px;'>"
        + "".join(parts)
        + "</div>"
    )


def plot_sentiment_distribution(df: pd.DataFrame):
    """Plot a futuristic Sentiment Split donut chart and Per-Item Confidence bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=HUD_BG)
    palette = {"POSITIVE": "#00f5d4", "NEGATIVE": "#ff6b8b"}

    # Left: Glowing Donut Chart for POSITIVE vs NEGATIVE
    ax0 = axes[0]
    ax0.set_facecolor(HUD_AX)
    counts = df["Sentiment"].value_counts()
    colors = [palette.get(lbl, "#38bdf8") for lbl in counts.index]
    wedges, texts, autotexts = ax0.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.0f%%",
        startangle=90,
        colors=colors,
        pctdistance=0.75,
        wedgeprops=dict(width=0.38, edgecolor=HUD_BG, linewidth=2.5),
        textprops=dict(color=HUD_TEXT, fontsize=10, fontweight="bold"),
    )
    for at in autotexts:
        at.set_color("#03131e")
        at.set_fontweight("bold")
    ax0.text(0, 0, f"{len(df)}\nTEXTS", ha="center", va="center", color="#00f5d4", fontsize=12, fontweight="bold")
    ax0.set_title("SENTIMENT SPLIT", color="#00f5d4", fontsize=11, fontweight="bold", pad=12)

    # Right: Per-Item Confidence Horizontal Bar Chart (avoids 1px spike on high-confidence batches)
    ax1 = axes[1]
    show_df = df.head(12).copy()
    labels = [f"#{i+1}: {str(t)[:22]}..." if len(str(t)) > 22 else f"#{i+1}: {t}" for i, t in enumerate(show_df["Text"])]
    confs = (show_df["Confidence"] * 100).tolist()
    bar_colors = [palette.get(s, "#38bdf8") for s in show_df["Sentiment"]]

    y_pos = range(len(labels))
    ax1.barh(y_pos, confs, color=bar_colors, height=0.62, edgecolor="#03131e", linewidth=0.8)
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    _style_ax(ax1)
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Confidence (%)")
    ax1.set_title("CONFIDENCE PER INPUT", color="#00f5d4", fontsize=11, fontweight="bold", pad=12)
    for idx, val in enumerate(confs):
        ax1.text(val + 1.5, idx, f"{val:.1f}%", va="center", color=HUD_TEXT, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    return fig


NER_COLORS: dict[str, str] = {
    "PER": "#a78bfa",    # Violet
    "ORG": "#00f5d4",    # Cyan
    "LOC": "#34d399",    # Emerald
    "MISC": "#fbbf24",   # Amber
    "DATE": "#38bdf8",   # Sky Blue
    "MONEY": "#ff6b8b",  # Coral
}


def render_ner_html(text: str, entities: list[dict[str, Any]]) -> str:
    """Render inline color-coded entity badges over the original text."""
    if not entities:
        return (
            "<div style='padding:14px; border-radius:8px; background:#061a28; "
            "border:1px solid rgba(0,245,212,0.25); line-height:1.8;'>"
            f"{html.escape(text)}</div>"
        )

    sorted_ents = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    parts: list[str] = []
    cursor = 0
    for ent in sorted_ents:
        start, end = ent["start"], ent["end"]
        if start < cursor:
            continue
        parts.append(html.escape(text[cursor:start]))
        label = ent["Label"]
        color = NER_COLORS.get(label, "#94a3b8")
        word = html.escape(text[start:end])
        badge = (
            f"<span style='background:{color}22; border:1px solid {color}; "
            f"border-radius:6px; padding:2px 7px; margin:0 2px; color:#e0f7fa; font-weight:600;'>"
            f"{word} <sup style='color:{color}; font-size:10px; font-weight:800;'>{label}</sup>"
            f"</span>"
        )
        parts.append(badge)
        cursor = end
    parts.append(html.escape(text[cursor:]))

    return (
        "<div style='padding:16px; border-radius:10px; background:#061a28; "
        "border:1px solid rgba(0,245,212,0.3); line-height:2.0; font-size:15px;'>"
        + "".join(parts)
        + "</div>"
    )


def plot_ner_distribution(df: pd.DataFrame):
    """Plot entity counts by category in futuristic HUD style."""
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=HUD_BG)
    counts = df["Label"].value_counts()
    labels = counts.index.tolist()
    values = counts.values.tolist()
    colors = [NER_COLORS.get(lbl, "#38bdf8") for lbl in labels]

    ax.bar(labels, values, color=colors, width=0.55, edgecolor=HUD_BG, linewidth=1.2)
    _style_ax(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=HUD_GRID)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("ENTITY CATEGORY DISTRIBUTION", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Count", fontsize=10)
    for idx, val in enumerate(values):
        ax.text(idx, val + max(values) * 0.04, str(val), ha="center", color="#00f5d4", fontweight="bold")
    ax.set_ylim(0, max(values) * 1.2)
    plt.tight_layout()
    return fig


def plot_similarity_heatmap(sentences: list[str], sim_matrix):
    """Plot a futuristic dark-HUD cosine similarity heatmap across sentences."""
    short_labels = [f"S{i+1}: {s[:24]}..." if len(s) > 24 else f"S{i+1}: {s}" for i, s in enumerate(sentences)]
    fig, ax = plt.subplots(figsize=(7.5, max(4.2, len(sentences) * 0.75)), facecolor=HUD_BG)
    sns.heatmap(
        sim_matrix,
        annot=True,
        fmt=".2f",
        cmap="mako",
        vmin=0.0,
        vmax=1.0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=1.0,
        linecolor=HUD_BG,
        cbar_kws={"label": "Cosine Similarity"},
        ax=ax,
    )
    ax.set_title("SEMANTIC COSINE SIMILARITY MATRIX", color="#00f5d4", fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors=HUD_TEXT, labelsize=9)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.label.set_color(HUD_TEXT)
    cbar.ax.tick_params(colors=HUD_TEXT)
    plt.tight_layout()
    return fig


def render_qa_highlight(context: str, start: int, end: int) -> str:
    """Highlight the extracted answer span inside the supporting context."""
    before = html.escape(context[:start])
    answer = html.escape(context[start:end])
    after = html.escape(context[end:])
    return (
        "<div style='padding:16px; border-radius:10px; background:#061a28; "
        "border:1px solid rgba(0,245,212,0.3); line-height:1.9; font-size:15px; color:#e0f7fa;'>"
        f"{before}<mark style='background:#00f5d4; color:#03131e; padding:2px 7px; "
        f"border-radius:5px; font-weight:800;'>{answer}</mark>{after}</div>"
    )


def plot_cosine_vector_diagram(cos_sim: float, lex_sim: float):
    """Plot a futuristic 2D Cosine Vector Angle Diagram + Semantic vs Lexical bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), facecolor=HUD_BG)

    # Left: 2D Geometric Cosine Angle Diagram
    ax0 = axes[0]
    ax0.set_facecolor(HUD_AX)
    clamped = max(-1.0, min(1.0, float(cos_sim)))
    theta_rad = math.acos(clamped)
    theta_deg = math.degrees(theta_rad)

    base_deg = 12.0
    base_rad = math.radians(base_deg)
    b_rad = base_rad + theta_rad

    # Draw subtle unit circle & axes
    circle = plt.Circle((0, 0), 1.0, color="#155e75", fill=False, linestyle="--", linewidth=1.1, alpha=0.6)
    ax0.add_patch(circle)
    ax0.axhline(0, color="#164e63", linewidth=0.8, alpha=0.6)
    ax0.axvline(0, color="#164e63", linewidth=0.8, alpha=0.6)

    # Vector A (Cyan) & Vector B (Coral)
    ax0.annotate(
        "",
        xy=(math.cos(base_rad), math.sin(base_rad)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.06,head_length=0.1", color="#00f5d4", lw=2.8),
    )
    ax0.annotate(
        "",
        xy=(math.cos(b_rad), math.sin(b_rad)),
        xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.06,head_length=0.1", color="#ff6b8b", lw=2.8),
    )

    # Angle Arc
    arc = Arc((0, 0), 0.55, 0.55, angle=0, theta1=base_deg, theta2=base_deg + theta_deg, color="#fbbf24", lw=2.0)
    ax0.add_patch(arc)

    mid_rad = base_rad + theta_rad / 2
    ax0.text(
        0.38 * math.cos(mid_rad),
        0.38 * math.sin(mid_rad),
        f"θ={theta_deg:.1f}°",
        color="#fbbf24",
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax0.text(
        1.12 * math.cos(base_rad),
        1.12 * math.sin(base_rad),
        "Vec A",
        color="#00f5d4",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax0.text(
        1.12 * math.cos(b_rad),
        1.12 * math.sin(b_rad),
        "Vec B",
        color="#ff6b8b",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
    )

    ax0.set_xlim(-1.28, 1.32)
    ax0.set_ylim(-0.35, 1.32)
    ax0.set_aspect("equal")
    ax0.set_xticks([])
    ax0.set_yticks([])
    for spine in ax0.spines.values():
        spine.set_color("#155e75")
    ax0.set_title(f"COSINE VECTOR ANGLE (cos θ = {cos_sim:.2f})", color="#00f5d4", fontsize=11, fontweight="bold", pad=10)

    # Right: Semantic vs Lexical Bar Comparison
    ax1 = axes[1]
    labels = ["Semantic\n(BERT Cosine)", "Lexical\n(Word Overlap)"]
    vals = [max(0.0, cos_sim) * 100, max(0.0, lex_sim) * 100]
    bars = ax1.bar(labels, vals, color=["#00f5d4", "#a78bfa"], width=0.48, edgecolor=HUD_BG)
    _style_ax(ax1)
    ax1.grid(axis="x", visible=False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=HUD_GRID)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Similarity (%)", fontsize=10)
    ax1.set_title("SEMANTIC VS LEXICAL SCORE", color="#00f5d4", fontsize=11, fontweight="bold", pad=10)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val:.1f}%", ha="center", color=HUD_TEXT, fontweight="bold")

    plt.tight_layout()
    return fig
