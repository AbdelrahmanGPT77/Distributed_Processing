"""
gui/charts.py
رسم الأربع رسومات المطلوبة بـ matplotlib (بتتحط في الواجهة أو في تقرير PDF).
The four required charts, drawn with matplotlib.
"""

from typing import Any, Dict, List

MODE_COLORS = {"Sequential": "#9bb8b2", "Multi-Core": "#2c6e65", "Distributed": "#3a9d8f"}


def chart_time_by_mode(ax, rows: List[Dict[str, Any]]) -> None:
    """1) زمن التنفيذ للأوضاع التلاتة (آخر تجربة لكل وضع)"""
    ax.set_title("Execution time by mode", fontsize=10)
    latest = {}
    for r in rows:
        latest[r["mode"]] = r["execution_time"]
    modes = [m for m in MODE_COLORS if m in latest]
    short = {"Sequential": "Seq", "Multi-Core": "Multi", "Distributed": "Dask"}
    ax.bar([short[m] for m in modes], [latest[m] for m in modes], color=[MODE_COLORS[m] for m in modes])
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("seconds", fontsize=8)


def chart_speedup(ax, rows: List[Dict[str, Any]]) -> None:
    """2) الـ speedup والـ efficiency مقابل عدد الـ workers"""
    ax.set_title("Speedup & efficiency", fontsize=10)
    par = [r for r in rows if r["mode"] != "Sequential"]
    best = {}
    for r in par:  # آخر نتيجة لكل عدد workers
        best[r["num_workers"]] = r
    workers = sorted(best)
    if workers:
        ax.plot(workers, [best[w]["speedup"] for w in workers], "o-", label="Speedup")
        ax.plot(workers, [best[w]["efficiency"] for w in workers], "s--", label="Efficiency")
        ax.legend()
    ax.set_xlabel("workers", fontsize=8)


def chart_chunk_size(ax, rows: List[Dict[str, Any]]) -> None:
    """3) تأثير حجم الـ chunk على الزمن الكلي"""
    ax.set_title("Chunk size vs time", fontsize=10)
    par = [r for r in rows if r["mode"] != "Sequential"]
    best = {}
    for r in par:
        best[r["chunk_size"]] = r["execution_time"]
    sizes = sorted(best)
    if sizes:
        ax.plot([str(s) for s in sizes], [best[s] for s in sizes], "o-", color="#3a9d8f")
        ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("chunk size", fontsize=8)
    ax.set_ylabel("seconds", fontsize=8)


def chart_worker_timeline(ax, row: Dict[str, Any]) -> None:
    """4) وقت شغل كل worker (بيبين توزيع الحمل)"""
    ax.set_title("Worker busy time", fontsize=10)
    times = (row or {}).get("worker_times") or {}
    names = sorted(times)
    if names:
        ax.barh(names, [times[n] for n in names], color="#2c6e65")
    ax.set_xlabel("seconds", fontsize=8)


def draw_all(fig, rows: List[Dict[str, Any]]) -> None:
    """بيرسم الأربع رسومات في figure واحدة"""
    fig.clear()
    axes = fig.subplots(2, 2)
    chart_time_by_mode(axes[0][0], rows)
    chart_speedup(axes[0][1], rows)
    chart_chunk_size(axes[1][0], rows)
    chart_worker_timeline(axes[1][1], rows[-1] if rows else {})
    try:  # constrained يعيد الترتيب لوحده لما النافذة تتغير
        fig.set_layout_engine("constrained")
    except Exception:
        fig.tight_layout(pad=1.5, h_pad=2.5, w_pad=2.5)


def export_pdf_report(path: str, rows: List[Dict[str, Any]]) -> None:
    """بونص: تقرير PDF فيه الرسومات وجدول آخر التجارب"""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    with PdfPages(path) as pdf:
        fig = Figure(figsize=(11, 8))
        draw_all(fig, rows)
        pdf.savefig(fig)
        fig2 = Figure(figsize=(11, 8))
        ax = fig2.add_subplot(111)
        ax.axis("off")
        ax.set_title("Last experiments", fontsize=10)
        cols = ["experiment_id", "algorithm", "mode", "num_workers", "execution_time", "speedup"]
        cells = [[str(r.get(c, "")) for c in cols] for r in rows[-20:]]
        if cells:
            ax.table(cellText=cells, colLabels=cols, loc="upper center")
        pdf.savefig(fig2)
