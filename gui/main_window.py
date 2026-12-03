"""
gui/main_window.py
النافذة الرئيسية + الشاشات الست: Dashboard, Selection, Config, Monitoring, Comparison, History
Main window with the six screens. Run from the project root:  python -m gui.main_window
"""

import multiprocessing as mp
import os
import sys
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk

# نضمن إن جذر المشروع في الـ path عشان imports تشتغل
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config.settings import (
    AVAILABLE_ALGORITHMS, AVAILABLE_MODES, CHUNK_SIZES, DEFAULT_CHUNK_SIZE,
    DEFAULT_RANDOM_SEED, DEFAULT_WORKERS, GRAPH_SIZES, KMEANS_SIZES, MONTE_CARLO_SIZES,
)
from gui import charts
from gui.ui_helpers import (
    HISTORY_COLUMNS, ExperimentRunner, add_to_history, build_run_list, cpu_percent,
    export_csv, load_history, save_history,
)

# ألوان الواجهة
BG = "#f1f7f5"          # خلفية فاتحة مخضرة
SIDEBAR = "#14463f"     # أخضر غامق للشريط الجانبي
ACCENT = "#2c6e65"      # اللون الأساسي (نفس لون Tabibi Go)
GREEN = "#3a9d8f"
RED = "#ef4444"
GREY = "#5f7d77"
TEXT = "#10302b"
BORDER = "#d5e6e1"
PILL = "#e8f5f2"        # خلفية العنصر النشط في القايمة
NAV_TEXT = "#cfe7e2"

# الخط: DM Sans لو متسطب (زي Stitch) وإلا Segoe UI
FONT = "Segoe UI"

NAV = ["Dashboard", "Selection", "Config", "Monitoring", "Comparison", "History"]

# أحجام البيانات الافتراضية لكل خوارزمية
SIZES = {
    "K-Means Clustering": KMEANS_SIZES,
    "Graph Processing": GRAPH_SIZES,
    "Monte Carlo Simulation": MONTE_CARLO_SIZES,
}
DEFAULT_EXTRA = {"K-Means Clustering": 5, "Graph Processing": 5, "Monte Carlo Simulation": 5}
EXTRA_LABEL = {
    "K-Means Clustering": "Number of clusters (K)",
    "Graph Processing": "Average degree",
    "Monte Carlo Simulation": "Extra parameter",
}


def to_int(text, name):
    """تحويل النص لرقم صحيح (بيقبل الفواصل 100,000)"""
    try:
        return int(str(text).replace(",", "").replace("_", "").strip())
    except ValueError:
        raise ValueError(f"{name} must be a whole number (for example 4), not \"{text}\"")


def make_button(parent, text, command, color=ACCENT, width=16):
    return tk.Button(parent, text=text, command=command, bg=color, fg="white",
                     activebackground=color, relief="flat", font=(FONT, 10, "bold"),
                     width=width, pady=6, cursor="hand2")


class Screen(tk.Frame):
    """الأب لكل الشاشات: عنوان + دالة refresh بتتنادى كل ما الشاشة تظهر"""

    title = ""

    def __init__(self, app):
        super().__init__(app.content, bg=BG)
        self.app = app
        tk.Label(self, text=self.title, bg=BG, fg=TEXT,
                 font=(FONT, 20, "bold")).pack(anchor="w", padx=20, pady=(15, 5))

    def refresh(self):
        pass


# ---------------------------------------------------------------- 1) Dashboard
class DashboardScreen(Screen):
    title = "Dashboard"

    def __init__(self, app):
        super().__init__(app)
        cards = tk.Frame(self, bg=BG)
        cards.pack(fill="x", padx=20, pady=10)
        self.values = {}
        for name in ["Experiments run", "Best speedup", "Fastest mode", "Last status"]:
            box = tk.Frame(cards, bg="white", padx=12, pady=10, highlightbackground=BORDER,
                           highlightthickness=1)
            box.pack(side="left", fill="x", expand=True, padx=(0, 10))
            tk.Label(box, text=name, bg="white", fg=GREY, font=(FONT, 9)).pack(anchor="w")
            lbl = tk.Label(box, text="-", bg="white", fg=ACCENT, font=(FONT, 14, "bold"))
            lbl.pack(anchor="w")
            self.values[name] = lbl

        tk.Label(self, text="Recent experiments", bg=BG, font=(FONT, 11, "bold")).pack(
            anchor="w", padx=20, pady=(10, 3))
        self.recent = tk.Listbox(self, height=8, font=("Consolas", 10), relief="flat")
        self.recent.pack(fill="x", padx=20)

        row = tk.Frame(self, bg=BG)
        row.pack(anchor="w", padx=20, pady=15)
        make_button(row, "Start new experiment", lambda: app.show("Selection"), width=22).pack(side="left")
        make_button(row, "Open history", lambda: app.show("History"), GREY).pack(side="left", padx=10)

    def refresh(self):
        rows = load_history()
        self.values["Experiments run"].config(text=str(len(rows)))
        speedups = [r.get("speedup", 1) for r in rows]
        self.values["Best speedup"].config(text=f"{max(speedups):.2f}x" if speedups else "-")
        if rows:
            fastest = min(rows, key=lambda r: r.get("execution_time", 1e9))
            self.values["Fastest mode"].config(text=fastest["mode"])
            self.values["Last status"].config(text=rows[-1].get("status", "-"))
        self.recent.delete(0, "end")
        for r in reversed(rows[-8:]):
            self.recent.insert("end", f"{r['experiment_id']}  {r['algorithm']:<24}{r['mode']:<12}"
                                      f"{r['execution_time']:>8.2f}s")


# ---------------------------------------------------------------- 2) Selection
class SelectionScreen(Screen):
    title = "Selection"

    def __init__(self, app):
        super().__init__(app)
        tk.Label(self, text="Choose the algorithm", bg=BG, font=(FONT, 11, "bold")).pack(
            anchor="w", padx=20, pady=(10, 3))
        descriptions = {
            "K-Means Clustering": "Cluster points into K groups",
            "Graph Processing": "BFS, shortest path, PageRank, degree centrality",
            "Monte Carlo Simulation": "Portfolio return, loss probability and VaR",
        }
        for name in AVAILABLE_ALGORITHMS:
            tk.Radiobutton(self, text=f"{name}  -  {descriptions[name]}", variable=app.algorithm,
                           value=name, bg=BG, font=(FONT, 11), anchor="w",
                           command=app.on_algorithm_change).pack(anchor="w", padx=30, pady=2)

        tk.Label(self, text="Choose the execution mode", bg=BG, font=(FONT, 11, "bold")).pack(
            anchor="w", padx=20, pady=(20, 3))
        mode_desc = {"Sequential": "one process", "Multi-Core": "multiprocessing pool",
                     "Distributed": "Dask LocalCluster"}
        for name in AVAILABLE_MODES:
            tk.Radiobutton(self, text=f"{name}  -  {mode_desc[name]}", variable=app.mode,
                           value=name, bg=BG, font=(FONT, 11), anchor="w").pack(
                anchor="w", padx=30, pady=2)

        tk.Label(self, text="Note: Monte Carlo runs a placeholder until its engine is added to the repo.",
                 bg=BG, fg=GREY, font=(FONT, 9)).pack(anchor="w", padx=20, pady=15)
        make_button(self, "Next: Config", lambda: app.show("Config")).pack(anchor="w", padx=20)


# ---------------------------------------------------------------- 3) Config
class ConfigScreen(Screen):
    title = "Config"

    def __init__(self, app):
        super().__init__(app)
        form = tk.Frame(self, bg="white", padx=20, pady=15, highlightbackground=BORDER,
                        highlightthickness=1)
        form.pack(fill="x", padx=20, pady=10)

        # مربعات الإدخال مرتبطة بمتغيرات في الـ App
        self.size_box = self._combo(form, "Dataset size", app.dataset_size, [], 0, 0)
        self.extra_label = tk.Label(form, bg="white", fg=GREY, font=(FONT, 9))
        self.extra_label.grid(row=0, column=1, sticky="w", padx=10)
        tk.Entry(form, textvariable=app.extra_param, width=18).grid(row=1, column=1, padx=10, sticky="w")
        self._entry(form, "Workers", app.num_workers, 0, 2)
        self._combo(form, "Chunk size", app.chunk_size, CHUNK_SIZES, 2, 0)
        self._entry(form, "Repetitions", app.repetitions, 2, 1)
        self._entry(form, "Random seed", app.seed, 2, 2)
        self._combo(form, "Scheduling", app.scheduling, ["Dynamic", "Static"], 4, 0)
        self._combo(form, "Dataset source", app.data_source, ["Generate", "Load file"], 4, 1)

        file_row = tk.Frame(form, bg="white")
        file_row.grid(row=6, column=0, columnspan=3, sticky="w", pady=(10, 0))
        tk.Label(file_row, text="Dataset file:", bg="white").pack(side="left")
        tk.Entry(file_row, textvariable=app.dataset_path, width=50).pack(side="left", padx=6)
        make_button(file_row, "Browse...", self.browse, GREY, 10).pack(side="left")

        tk.Checkbutton(form, text="Load balancing", variable=app.load_balancing, bg="white").grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(10, 0))
        tk.Checkbutton(form, text="Simulate worker failure", variable=app.simulate_failure,
                       bg="white").grid(row=8, column=0, columnspan=3, sticky="w")
        tk.Checkbutton(form, text="Run a Sequential baseline first (for speedup)",
                       variable=app.baseline, bg="white").grid(row=9, column=0, columnspan=3, sticky="w")

        self.summary = tk.Label(self, bg=BG, fg=GREY, font=(FONT, 10))
        self.summary.pack(anchor="w", padx=20)
        row = tk.Frame(self, bg=BG)
        row.pack(anchor="w", padx=20, pady=15)
        make_button(row, "Start", app.start_experiment, GREEN, 14).pack(side="left")
        make_button(row, "Stop", app.stop_experiment, RED, 14).pack(side="left", padx=10)
        make_button(row, "Reset defaults", app.reset_defaults, GREY, 16).pack(side="left")

    def _entry(self, parent, label, var, row, col):
        tk.Label(parent, text=label, bg="white", fg=GREY, font=(FONT, 9)).grid(
            row=row, column=col, sticky="w", padx=10)
        tk.Entry(parent, textvariable=var, width=18).grid(row=row + 1, column=col, padx=10, pady=(0, 8), sticky="w")

    def _combo(self, parent, label, var, values, row, col):
        tk.Label(parent, text=label, bg="white", fg=GREY, font=(FONT, 9)).grid(
            row=row, column=col, sticky="w", padx=10)
        box = ttk.Combobox(parent, textvariable=var, values=values, width=16)
        box.grid(row=row + 1, column=col, padx=10, pady=(0, 8), sticky="w")
        return box

    def browse(self):
        path = filedialog.askopenfilename(filetypes=[("Data files", "*.csv *.npy *.txt"), ("All", "*.*")])
        if path:
            self.app.dataset_path.set(path)
            self.app.data_source.set("Load file")

    def refresh(self):
        alg = self.app.algorithm.get()
        self.size_box.config(values=SIZES[alg])
        self.extra_label.config(text=EXTRA_LABEL[alg])
        self.summary.config(text=f"Selected: {alg}  |  mode: {self.app.mode.get()}  "
                                 f"(change them from the Selection screen)")


# ---------------------------------------------------------------- 4) Monitoring
class MonitoringScreen(Screen):
    title = "Monitoring"

    def __init__(self, app):
        super().__init__(app)
        self.info = tk.Label(self, bg=BG, fg=GREY, font=(FONT, 10), text="No experiment running")
        self.info.pack(anchor="w", padx=20)
        self.bar = ttk.Progressbar(self, length=700, mode="determinate", maximum=100,
                                   style="Theme.Horizontal.TProgressbar")
        self.bar.pack(anchor="w", padx=20, pady=8)

        cards = tk.Frame(self, bg=BG)
        cards.pack(fill="x", padx=20)
        self.values = {}
        for name, color in [("Workers", ACCENT), ("Completed", GREEN),
                            ("Failed", RED), ("Elapsed", SIDEBAR),
                            ("CPU", "#e0a030"), ("RAM MB", "#8b5cf6")]:
            box = tk.Frame(cards, bg="white", padx=8, pady=6, highlightbackground=BORDER,
                           highlightthickness=1)
            box.pack(side="left", fill="x", expand=True, padx=(0, 6))
            tk.Label(box, text=name, bg="white", fg=GREY, font=(FONT, 9)).pack(anchor="w")
            lbl = tk.Label(box, text="-", bg="white", fg=color, font=(FONT, 12, "bold"))
            lbl.pack(anchor="w")
            self.values[name] = lbl

        # رسمتين حيتين: CPU و RAM
        self.fig = Figure(figsize=(8, 2.6), dpi=90)
        self.ax_cpu = self.fig.add_subplot(121)
        self.ax_ram = self.fig.add_subplot(122)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(anchor="w", padx=20, pady=8)

        self.log = tk.Text(self, height=7, font=("Consolas", 9), state="disabled")
        self.log.pack(fill="x", padx=20)
        make_button(self, "Stop", app.stop_experiment, RED, 12).pack(anchor="e", padx=20, pady=6)

    def add_log(self, line):
        self.log.config(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def clear(self):
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")
        self.bar["value"] = 0

    def update_live(self, st):
        """تحديث الأرقام والرسومات من حالة التجربة st"""
        self.info.config(text=st["info"])
        self.bar["value"] = st["progress"]
        self.values["Workers"].config(text=str(st["workers"]))
        self.values["Completed"].config(text=str(st["completed"]))
        self.values["Failed"].config(text=str(st["failed"]))
        self.values["Elapsed"].config(text=f"{st['elapsed']:.1f}s")
        self.values["CPU"].config(text=f"{st['cpu'][-1]:.0f}%" if st["cpu"] else "-")
        self.values["RAM MB"].config(text=f"{st['ram'][-1]:.0f}" if st["ram"] else "-")
        for ax, data, title, color in [(self.ax_cpu, st["cpu"], "CPU %", "#e0a030"),
                                       (self.ax_ram, st["ram"], "RAM (MB)", "#8b5cf6")]:
            ax.clear()
            ax.set_title(title, fontsize=9)
            ax.plot(data[-60:], color=color)
        self.fig.tight_layout()
        self.canvas.draw_idle()


# ---------------------------------------------------------------- 5) Comparison
class ComparisonScreen(Screen):
    title = "Comparison"

    def __init__(self, app):
        super().__init__(app)
        top = tk.Frame(self, bg=BG)
        top.pack(anchor="w", padx=20)
        tk.Label(top, text="Algorithm:", bg=BG).pack(side="left")
        self.filter = tk.StringVar(value="All")
        box = ttk.Combobox(top, textvariable=self.filter, width=26, state="readonly",
                           values=["All"] + AVAILABLE_ALGORITHMS)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.fig = Figure(figsize=(9, 6), dpi=90)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=8)

    def rows(self):
        rows = load_history()
        if self.filter.get() != "All":
            rows = [r for r in rows if r["algorithm"] == self.filter.get()]
        return rows

    def refresh(self):
        charts.draw_all(self.fig, self.rows())
        self.canvas.draw_idle()


# ---------------------------------------------------------------- 6) History
class HistoryScreen(Screen):
    title = "History"

    def __init__(self, app):
        super().__init__(app)
        # (اسم العمود، العنوان المختصر، العرض)
        spec = [("experiment_id", "ID", 80), ("timestamp", "Time", 125), ("algorithm", "Algorithm", 125),
                ("mode", "Mode", 85), ("num_workers", "Workers", 62), ("execution_time", "Time (s)", 68),
                ("speedup", "Speedup", 66), ("failed_tasks", "Failed", 55)]
        cols = [c[0] for c in spec]
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=16)
        for name, head, width in spec:
            self.tree.heading(name, text=head)
            self.tree.column(name, width=width, minwidth=width, stretch=True)
        self.tree.pack(fill="x", padx=20, pady=8)
        self.cols = cols
        row = tk.Frame(self, bg=BG)
        row.pack(anchor="w", padx=20)
        make_button(row, "Export CSV", self.export_csv, GREEN, 14).pack(side="left")
        make_button(row, "Export PDF report", self.export_pdf, GREY, 18).pack(side="left", padx=8)
        make_button(row, "Clear history", self.clear, RED, 14).pack(side="left")

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for r in reversed(load_history()):
            self.tree.insert("", "end", values=[r.get(c, "") for c in self.cols])

    def export_csv(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            export_csv(path, load_history())
            messagebox.showinfo("Export", f"Saved {path}")

    def export_pdf(self):
        path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF", "*.pdf")])
        if path:
            charts.export_pdf_report(path, load_history())
            messagebox.showinfo("Export", f"Saved {path}")

    def clear(self):
        if messagebox.askyesno("Clear history", "Delete all saved experiments?"):
            save_history([])
            self.refresh()


# ---------------------------------------------------------------- النافذة الرئيسية
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DistCompute Studio")
        self.geometry("1150x720")
        self.configure(bg=BG)
        global FONT
        if "DM Sans" in tkfont.families():
            FONT = "DM Sans"

        # لون شريط التقدم بنفس أخضر الثيم
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Theme.Horizontal.TProgressbar", background=ACCENT, troughcolor=BORDER,
                        bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT)

        # متغيرات الإعدادات (مشتركة بين الشاشات)
        self.algorithm = tk.StringVar(value=AVAILABLE_ALGORITHMS[0])
        self.mode = tk.StringVar(value=AVAILABLE_MODES[1])
        self.dataset_size = tk.StringVar()
        self.extra_param = tk.StringVar()
        self.num_workers = tk.StringVar()
        self.chunk_size = tk.StringVar()
        self.repetitions = tk.StringVar()
        self.seed = tk.StringVar()
        self.scheduling = tk.StringVar()
        self.data_source = tk.StringVar()
        self.dataset_path = tk.StringVar()
        self.load_balancing = tk.BooleanVar()
        self.simulate_failure = tk.BooleanVar()
        self.baseline = tk.BooleanVar()
        self.reset_defaults()

        self.runner = ExperimentRunner()
        self.run_state = None  # حالة التجربة الشغالة

        # الشريط الجانبي
        side = tk.Frame(self, bg=SIDEBAR, width=190)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="DistCompute\nStudio", bg=SIDEBAR, fg="white",
                 font=(FONT, 15, "bold"), justify="left").pack(anchor="w", padx=18, pady=20)
        self.nav_buttons = {}
        for i, name in enumerate(NAV, 1):
            btn = tk.Button(side, text=f"{i}. {name}", anchor="w", relief="flat", bg=SIDEBAR,
                            fg=NAV_TEXT, activebackground=PILL, font=(FONT, 11),
                            padx=15, pady=8, command=lambda n=name: self.show(n))
            btn.pack(fill="x", padx=8, pady=2)
            self.nav_buttons[name] = btn

        self.content = tk.Frame(self, bg=BG)
        self.content.pack(side="left", fill="both", expand=True)
        classes = [DashboardScreen, SelectionScreen, ConfigScreen, MonitoringScreen,
                   ComparisonScreen, HistoryScreen]
        self.screens = {c.title: c(self) for c in classes}
        self.current = None
        self.show("Dashboard")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---- التنقل
    def show(self, name):
        if self.current:
            self.screens[self.current].pack_forget()
            self.nav_buttons[self.current].config(bg=SIDEBAR, fg=NAV_TEXT)
        self.current = name
        self.screens[name].refresh()
        self.screens[name].pack(fill="both", expand=True)
        self.nav_buttons[name].config(bg=PILL, fg=SIDEBAR)

    # ---- الإعدادات
    def reset_defaults(self):
        self.dataset_size.set(f"{SIZES[self.algorithm.get()][1]:,}")
        self.extra_param.set(str(DEFAULT_EXTRA[self.algorithm.get()]))
        self.num_workers.set(str(DEFAULT_WORKERS))
        self.chunk_size.set(str(DEFAULT_CHUNK_SIZE))
        self.repetitions.set("1")
        self.seed.set(str(DEFAULT_RANDOM_SEED))
        self.scheduling.set("Dynamic")
        self.data_source.set("Generate")
        self.dataset_path.set("")
        self.load_balancing.set(True)
        self.simulate_failure.set(False)
        self.baseline.set(True)

    def on_algorithm_change(self):
        """لما تتغير الخوارزمية نرجع حجم البيانات والبارامتر للقيم المناسبة"""
        alg = self.algorithm.get()
        self.dataset_size.set(f"{SIZES[alg][1]:,}")
        self.extra_param.set(str(DEFAULT_EXTRA[alg]))

    def read_config(self):
        """قراءة الإعدادات من الشاشة وتحويلها لـ dict بنفس حقول ExperimentConfig"""
        cfg = {
            "algorithm": self.algorithm.get(),
            "mode": self.mode.get(),
            "dataset_size": to_int(self.dataset_size.get(), "Dataset size"),
            "extra_param": to_int(self.extra_param.get(), "Extra parameter"),
            "num_workers": to_int(self.num_workers.get(), "Workers"),
            "chunk_size": to_int(self.chunk_size.get(), "Chunk size"),
            "repetitions": to_int(self.repetitions.get(), "Repetitions"),
            "random_seed": to_int(self.seed.get(), "Random seed"),
            "scheduling_type": self.scheduling.get(),
            "enable_load_balancing": self.load_balancing.get(),
            "simulate_worker_failure": self.simulate_failure.get(),
            "dataset_path": None,
        }
        if self.data_source.get() == "Load file":
            path = self.dataset_path.get().strip()
            if not os.path.isfile(path):
                raise ValueError("Choose an existing dataset file or switch the source to Generate")
            cfg["dataset_path"] = path
        for key in ("dataset_size", "num_workers", "chunk_size", "repetitions"):
            if cfg[key] < 1:
                raise ValueError(f"{key} must be at least 1")
        return cfg

    # ---- تشغيل وإيقاف
    def start_experiment(self):
        if self.runner.is_running():
            messagebox.showinfo("Busy", "An experiment is already running.")
            return
        try:
            cfg = self.read_config()
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return
        runs = build_run_list(cfg, self.baseline.get())
        mon = self.screens["Monitoring"]
        mon.clear()
        self.run_state = {
            "total": len(runs), "done": 0, "completed": 0, "failed": 0, "workers": 0,
            "t0": time.time(), "run_t0": time.time(), "last_time": None, "elapsed": 0.0,
            "cpu": [], "ram": [], "progress": 0, "finished": False,
            "info": f"{cfg['algorithm']} | {cfg['mode']} | {cfg['num_workers']} workers | run 1 of {len(runs)}",
        }
        cpu_percent()  # أول قراءة بترجع 0 فنتجاهلها
        self.runner.start(runs)
        mon.add_log(f"Started {len(runs)} run(s)")
        self.show("Monitoring")
        self.after(500, self.tick)

    def stop_experiment(self):
        if self.runner.is_running():
            self.runner.stop()
            self.screens["Monitoring"].add_log("Stopped by user")
            self.finish("Stopped")
        else:
            messagebox.showinfo("Stop", "No experiment is running.")

    def tick(self):
        """بتتنادى كل نص ثانية: بتقرا النتايج الجديدة وبتحدث الشاشة"""
        st, mon = self.run_state, self.screens["Monitoring"]
        if st is None or st["finished"]:
            return
        alive = self.runner.is_running()
        msgs = self.runner.poll()
        finished = False
        for kind, data in msgs:
            if kind == "result":
                add_to_history(data)
                st["done"] += 1
                st["completed"] += data.get("completed_tasks", 0)
                st["failed"] += data.get("failed_tasks", 0)
                st["last_time"] = data.get("execution_time")
                st["run_t0"] = time.time()
                mon.add_log(f"{data['experiment_id']} {data['mode']}: {data['execution_time']:.2f}s, "
                            f"speedup {data.get('speedup', 1)}")
                for line in data.get("logs", [])[:6]:
                    mon.add_log("   " + line)
            elif kind == "error":
                mon.add_log("ERROR: " + data)
                messagebox.showerror("Experiment failed", data)
            elif kind == "done":
                finished = True
        if finished or (not alive and not msgs):
            self.finish("Completed")
            return
        # قياسات حية
        st["elapsed"] = time.time() - st["t0"]
        st["cpu"].append(cpu_percent())
        st["ram"].append(self.runner.ram_mb())
        try:
            wanted = to_int(self.num_workers.get(), "Workers")
        except ValueError:
            wanted = 1
        st["workers"] = 1 if self.mode.get() == "Sequential" else min(wanted, self.runner.child_count())
        # التقدم: عدد التجارب الخلصانة + تقدير للتجربة الحالية (تقريبي)
        est = st["last_time"] or 10.0
        part = min(0.9, (time.time() - st["run_t0"]) / max(est, 0.5))
        st["progress"] = 100.0 * (st["done"] + part) / st["total"]
        st["info"] = (f"{self.algorithm.get()} | {self.mode.get()} | run "
                      f"{min(st['done'] + 1, st['total'])} of {st['total']}")
        mon.update_live(st)
        self.after(500, self.tick)

    def finish(self, status):
        st = self.run_state
        if st is None:
            return
        st["finished"] = True
        st["progress"] = 100 if status == "Completed" else st["progress"]
        st["info"] = f"{status} | {st['done']} of {st['total']} run(s) finished"
        st["workers"] = 0
        self.screens["Monitoring"].update_live(st)
        self.screens["Monitoring"].add_log(st["info"])

    def on_close(self):
        self.runner.stop()
        self.destroy()


def main():
    mp.freeze_support()
    App().mainloop()


if __name__ == "__main__":
    main()
