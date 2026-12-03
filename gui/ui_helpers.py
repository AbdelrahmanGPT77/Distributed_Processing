"""
gui/ui_helpers.py
دوال مساعدة للواجهة: تشغيل التجربة في process منفصلة، قياس CPU/RAM، وحفظ السجل.
Helpers for the GUI: run experiments in a separate process, sample CPU/RAM, save history.
"""

import csv
import json
import multiprocessing as mp
import os
import sys
from typing import Any, Dict, List

try:
    import psutil
except ImportError:
    psutil = None

# مسار جذر المشروع (فولدر فيه main.py)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY_PATH = os.path.join(ROOT, "data", "experiments_history.json")

# الأعمدة اللي بتظهر في جدول السجل وملف CSV
HISTORY_COLUMNS = [
    "experiment_id", "timestamp", "algorithm", "mode", "dataset_size",
    "num_workers", "chunk_size", "execution_time", "speedup", "efficiency",
    "cpu_usage_avg", "memory_peak_mb", "completed_tasks", "failed_tasks", "status",
]


# ---------------------------------------------------------------- التشغيل
def _experiment_worker(cfg_dicts: List[Dict[str, Any]], out_q) -> None:
    """بتشتغل جوه process منفصلة: بتنفذ التجارب واحدة واحدة وتبعت كل نتيجة في الـ queue"""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from main import build_engine
    from core.schemas import ExperimentConfig

    engine = build_engine()  # نفس الـ engine لكل التجارب عشان الـ speedup يتحسب
    for cfg in cfg_dicts:
        try:
            result = engine.run_experiment(ExperimentConfig(**cfg))
            out_q.put(("result", result.to_dict()))
        except Exception as exc:  # أي خطأ نبلغ بيه الواجهة ونوقف
            out_q.put(("error", f"{type(exc).__name__}: {exc}"))
            break
    out_q.put(("done", None))


class ExperimentRunner:
    """بتشغل التجارب في الخلفية عشان الواجهة متهنجش، وتقدر توقفها"""

    def __init__(self):
        self.proc = None
        self.queue = None

    def start(self, cfg_dicts: List[Dict[str, Any]]) -> None:
        ctx = mp.get_context("spawn")  # spawn هو المستخدم في ويندوز
        self.queue = ctx.Queue()
        self.proc = ctx.Process(target=_experiment_worker, args=(cfg_dicts, self.queue))
        self.proc.start()

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    def poll(self) -> List[tuple]:
        """بترجع كل الرسائل الجديدة من التجربة (من غير ما تستنى)"""
        msgs = []
        while self.queue is not None:
            try:
                msgs.append(self.queue.get_nowait())
            except Exception:
                break
        return msgs

    def stop(self) -> None:
        """إيقاف التجربة وكل الـ workers اللي فتحتها"""
        if self.proc is None:
            return
        if psutil is not None:
            try:
                parent = psutil.Process(self.proc.pid)
                for child in parent.children(recursive=True):
                    child.kill()
            except Exception:
                pass
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc.join(timeout=3)

    def child_count(self) -> int:
        """عدد العمليات الفرعية الشغالة (تقريب لعدد الـ workers)"""
        if psutil is None or not self.is_running():
            return 0
        try:
            return len(psutil.Process(self.proc.pid).children(recursive=True))
        except Exception:
            return 0

    def ram_mb(self) -> float:
        """مجموع RAM بتاعة التجربة وكل الـ workers بالـ MB"""
        if psutil is None or not self.is_running():
            return 0.0
        try:
            parent = psutil.Process(self.proc.pid)
            procs = [parent] + parent.children(recursive=True)
            total = 0
            for p in procs:
                try:
                    total += p.memory_info().rss
                except Exception:
                    pass
            return total / (1024 * 1024)
        except Exception:
            return 0.0


def cpu_percent() -> float:
    """استهلاك CPU للجهاز كله دلوقتي"""
    return psutil.cpu_percent(interval=None) if psutil else 0.0


def build_run_list(cfg: Dict[str, Any], baseline: bool) -> List[Dict[str, Any]]:
    """قايمة التجارب: baseline Sequential الأول (عشان الـ speedup) وبعدين التجربة × عدد التكرارات"""
    runs = []
    if baseline and cfg["mode"] != "Sequential":
        base = dict(cfg, mode="Sequential", num_workers=1, repetitions=1)
        runs.append(base)
    for _ in range(max(1, int(cfg.get("repetitions", 1)))):
        runs.append(dict(cfg))
    return runs


# ---------------------------------------------------------------- السجل
def load_history() -> List[Dict[str, Any]]:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save_history(rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=2)


def add_to_history(result: Dict[str, Any]) -> None:
    rows = load_history()
    rows.append(result)
    save_history(rows)


def export_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt_seconds(value: float) -> str:
    return f"{value:.2f}s"
