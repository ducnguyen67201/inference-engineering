"""Plot the client-observed milestones for two staggered streaming requests."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


WAIT_COLOR = "#718097"
STREAM_COLOR = "#007d77"
TEXT_COLOR = "#172635"
GRID_COLOR = "#e3e9ef"


def _draw_requests(axis, requests, limit_ms):
    milestones = (
        ("sent", "o", WAIT_COLOR),
        ("first_text", "D", STREAM_COLOR),
        ("finished", "s", STREAM_COLOR),
    )
    for row, request in enumerate(requests):
        lane = 1 - row
        timing = request["timeline_ms"]
        axis.hlines(lane, timing["sent"], timing["first_text"], color=WAIT_COLOR, linewidth=8)
        axis.hlines(
            lane, timing["first_text"], timing["finished"], color=STREAM_COLOR, linewidth=8,
        )
        for event, marker, color in milestones:
            if timing[event] <= limit_ms:
                axis.plot(
                    timing[event], lane, marker=marker, color=color, markeredgecolor="white",
                    markeredgewidth=1.1, markersize=7, zorder=4, clip_on=False,
                )
    axis.set(xlim=(0, limit_ms), ylim=(-0.55, 1.55), yticks=(1, 0))
    axis.tick_params(length=0, colors=TEXT_COLOR)
    axis.tick_params(axis="y", pad=9)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID_COLOR)


def save_timeline(run, output_path):
    """Save a PNG of one trial using times in milliseconds from the shared origin."""
    by_label = {request["label"]: request for request in run["requests"]}
    requests = [by_label["A"], by_label["B"]]
    timing_a, timing_b = (request["timeline_ms"] for request in requests)
    a_finish = timing_a["finished"]
    b_first = timing_b["first_text"]
    full_limit = max(a_finish, timing_b["finished"], 1) * 1.06
    b_arrival = max(timing_b["sent"], 1)
    early_end = b_first if b_first <= 3 * b_arrival else b_arrival
    early_limit = min(full_limit, early_end * 1.35)
    overlap_end = min(a_finish, timing_b["finished"])

    figure = Figure(figsize=(11.2, 4.9), facecolor="white")
    FigureCanvasAgg(figure)
    early, full = figure.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.7)})
    figure.subplots_adjust(left=0.14, right=0.96, top=0.68, bottom=0.36, wspace=0.17)
    figure.text(0.06, 0.92, "Staggered requests on MLX", fontsize=23,
                fontweight="bold", color=TEXT_COLOR)

    delta_ms = abs(a_finish - b_first)
    if run["b_first_before_a_finished"]:
        summary = f"B produced first text {delta_ms:,.0f} ms before A finished."
    elif b_first == a_finish:
        summary = "B produced first text as A finished."
    else:
        summary = f"B produced first text {delta_ms:,.0f} ms after A finished."
    figure.text(0.06, 0.85, summary, fontsize=12, color=STREAM_COLOR)

    for axis, limit, title in (
        (early, early_limit, "Early activity"),
        (full, full_limit, "Full timeline"),
    ):
        if run["b_first_before_a_finished"] and overlap_end > b_first:
            axis.axvspan(b_first, overlap_end, color=STREAM_COLOR, alpha=0.09)
        axis.axvline(b_first, color=STREAM_COLOR, alpha=0.55, linestyle="--", linewidth=1)
        axis.axvline(a_finish, color=WAIT_COLOR, alpha=0.55, linestyle="--", linewidth=1)
        _draw_requests(axis, requests, limit)
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)

    early.set_yticklabels(("A · long", "B · short"))
    full.set_yticklabels([])
    figure.text(0.55, 0.27, "Client time from experiment start (ms)", ha="center",
                fontsize=10, color=TEXT_COLOR)
    legend = [
        Line2D([], [], color=WAIT_COLOR, linewidth=5, label="Waiting for text"),
        Line2D([], [], color=STREAM_COLOR, linewidth=5, label="Streaming"),
        Line2D([], [], color=WAIT_COLOR, marker="o", linestyle="none", label="Sent"),
        Line2D([], [], color=STREAM_COLOR, marker="D", linestyle="none", label="First text"),
        Line2D([], [], color=STREAM_COLOR, marker="s", linestyle="none", label="Finished"),
    ]
    if run["b_first_before_a_finished"] and overlap_end > b_first:
        legend.append(Patch(facecolor=STREAM_COLOR, alpha=0.09, label="Stream overlap"))
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.52, 0.12),
                  ncol=len(legend), frameon=False, fontsize=9)
    for row, request in enumerate(requests):
        timing = request["timeline_ms"]
        details = (
            f"{request['label']}   Sent {timing['sent']:,.1f} ms   ·   "
            f"First text {timing['first_text']:,.1f} ms   ·   "
            f"Finished {timing['finished']:,.1f} ms   ·   {request['output_tokens']} output tokens"
        )
        figure.text(0.06, 0.085 - row * 0.045, details, fontsize=9, color=TEXT_COLOR)
    figure.savefig(output_path, dpi=160)
