import io
import itertools
import json
import warnings
from contextlib import redirect_stdout
from pathlib import Path
warnings.filterwarnings(
    "ignore",
    message="enable_nested_tensor is True, but self.use_nested_tensor is False*",
    category=UserWarning,
)
import os
import sys
import time
import copy
import math
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_processing import load_and_preprocess_data, split_data_by_month, PVDataset
from metrics_utils import calculate_metrics

# =============================================================================
# [2026 temporal test] SELF-CONTAINED ADDITIONS (timing, resources, log, 2026 test,
# one CSV + one TXT output). Nothing below changes the modelling method:
# preprocessing/QC rules, 80/10/10 monthly split, grid search, model selection,
# seed 42 and final training are those of the validated campaign.
# * The pipeline receives ONLY the rows before CUTOFF_DATE (2026-01-01).
# * The rows from CUTOFF_DATE on are pre-processed separately with the same QC
#   rules (same load_and_preprocess_data) and used ONLY as an external test of the
#   already selected final model (never for grid search / selection).
# * Output: ONE CSV + ONE TXT, saved next to the script and named after it
#   (e.g. lstm_16h.csv / lstm_16h.txt).
# Optional packages for resource monitoring:  pip install psutil nvidia-ml-py
# =============================================================================

import datetime as _dt
import inspect
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# ---------------------------------------------------------------------------
# Configuration of this run
# ---------------------------------------------------------------------------
SEED = 42                                  # same seed as the validated campaign
CUTOFF_DATE = "2026-01-01"                 # < cutoff: development data, >= cutoff: external test
RESOURCE_SAMPLING_INTERVAL_S = 1.0         # resource sampling period during training
MIN_RELIABLE_CPU_WALL_S = 0.2              # shorter trainings: CPU % not reported (timer resolution)
SAVE_MODELS = False                        # True: also save final model weights + scalers (extra files)
TARGET = "power_cittadella"
DAYTIME_HOURS_16H = list(range(5, 21))     # 05:00-20:00 UTC (16-hour variants)

RUN = None          # the active Run object (created by run_main)


# ---------------------------------------------------------------------------
# Script identification (canonical names, independent of label typos)
# ---------------------------------------------------------------------------
_MODEL_PATTERNS = [
    (r"^ridge", "Ridge", "ML"),
    (r"^random_forest", "RandomForest", "ML"),
    (r"^linear_regression", "LinearRegression", "ML"),
    (r"^lasso", "Lasso", "ML"),
    (r"^lightgbm", "LightGBM", "ML"),
    (r"^xgboost", "XGBoost", "ML"),
    (r"^svr", "SVR", "ML"),
    (r"^autoformer", "Autoformer", "DL"),
    (r"^gru", "GRU", "DL"),
    (r"^lstm", "LSTM", "DL"),
    (r"^mamba", "Mamba", "DL"),
    (r"^min_?gru", "MinGRU", "DL"),
    (r"^min_?lstm", "MinLSTM", "DL"),
    (r"^patchtst", "PatchTST", "DL"),
    (r"^timesnet", "TimesNet", "DL"),
    (r"^transformer", "Transformer", "DL"),
    (r"^temporal_cnn", "TemporalCNN", "DL"),
]


def identify_script(stem):
    low = stem.lower()
    model, family = stem, "?"
    for pattern, name, fam in _MODEL_PATTERNS:
        if re.match(pattern, low):
            model, family = name, fam
            break
    if "16h" in low or "16hour" in low:
        variant = "16h"
    elif "historical" in low:
        variant = "historical_irradiance"
    elif re.search(r"(^|_)mae(_|\(|$)", low):
        variant = "24h_MAE_selection"
    else:
        variant = "24h"
    selection = "MAE" if variant == "24h_MAE_selection" else "RMSE"
    return model, family, variant, selection


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _now():
    return _dt.datetime.now().astimezone()


def _iso(t):
    return t.isoformat(timespec="seconds") if t is not None else None


def _to_float(v):
    try:
        if v is None:
            return None
        arr = np.asarray(v)
        if arr.size != 1:
            return None
        return float(arr.reshape(-1)[0])
    except Exception:
        return None


def _clean_metrics(metrics):
    out = {}
    for k, v in (metrics or {}).items():
        fv = _to_float(v)
        if fv is not None:
            out[str(k)] = fv
    return out


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _int_like_columns(df):
    """Write integer-valued columns (Seed, Epochs, day counts, ...) as integers, not 42.0."""
    df = df.copy()
    for c in df.columns:
        col = df[c]
        if col.dtype.kind == "f":
            vals = col.dropna()
            if len(vals) and np.all(np.isfinite(vals)) and np.all(vals == np.round(vals)) \
                    and c in _INTEGER_COLUMNS:
                df[c] = col.astype("Int64")
        elif col.dtype == object and c in _INTEGER_COLUMNS:
            df[c] = col.map(lambda v: int(v) if isinstance(v, float) and np.isfinite(v) and v == round(v) else v)
    return df


_INTEGER_COLUMNS = {"Seed", "Epochs", "Epochs_Run", "Max_Epochs", "Early_Stopping_Epoch", "Early_Stopping_Patience",
                    "Best_Epoch", "N_Train_Days", "N_Validation_Days", "N_Test10_Days", "N_Test2026_Days",
                    "Grid_N_Experiments", "CPU_Logical_Cores", "Resource_Samples", "hour"}


def _atomic_to_csv(df, path):
    df = _int_like_columns(df)
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _torch():
    try:
        import torch  # noqa
        return torch
    except Exception:
        return None


def _is_cuda(device):
    if device is None:
        return False
    return "cuda" in str(device)


# ---------------------------------------------------------------------------
# Training-loop notes (filled by the patched train_and_validate functions)
# ---------------------------------------------------------------------------
_LAST_TRAIN_INFO = {}


def note_training(epochs_run, max_epochs, early_stopped, best_epoch, best_val_loss, patience=None):
    """Called at the end of every train_and_validate()."""
    _LAST_TRAIN_INFO.clear()
    _LAST_TRAIN_INFO.update({
        "Epochs_Run": int(epochs_run),
        "Max_Epochs": int(max_epochs),
        "Early_Stopping_Triggered": bool(early_stopped),
        "Early_Stopping_Epoch": int(epochs_run) if early_stopped else None,
        "Best_Epoch": int(best_epoch) if best_epoch is not None else None,
        "Best_Validation_Loss": _to_float(best_val_loss),
        "Early_Stopping_Patience": int(patience) if patience is not None else None,
    })


def _pop_train_info():
    info = dict(_LAST_TRAIN_INFO)
    _LAST_TRAIN_INFO.clear()
    return info


# ---------------------------------------------------------------------------
# GPU probe (NVML -> nvidia-smi -> none)
# ---------------------------------------------------------------------------
class _GpuProbe:
    def __init__(self, device):
        self.mode = None
        self.name = None
        self.index = 0
        self.notes = []
        torch = _torch()
        try:
            if torch is not None and _is_cuda(device):
                idx = torch.device(device).index
                logical = idx if idx is not None else torch.cuda.current_device()
                visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
                if visible:
                    ids = [v.strip() for v in visible.split(",") if v.strip()]
                    self.index = int(ids[logical]) if logical < len(ids) and ids[logical].isdigit() else logical
                else:
                    self.index = logical
                self.name = torch.cuda.get_device_name(logical)
        except Exception as exc:
            self.notes.append(f"gpu index: {exc}")
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self.mode = "nvml"
            if self.name is None:
                n = pynvml.nvmlDeviceGetName(self._handle)
                self.name = n.decode() if isinstance(n, bytes) else n
        except Exception:
            if shutil.which("nvidia-smi"):
                self.mode = "nvidia-smi"
            else:
                self.notes.append("GPU utilisation not available (install nvidia-ml-py)")

    def read(self):
        """Return (gpu_util_percent, device_mem_used_MB, process_mem_used_MB)."""
        try:
            if self.mode == "nvml":
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / 2**20
                proc_mem = None
                try:
                    pid = os.getpid()
                    for p in self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle):
                        if p.pid == pid and p.usedGpuMemory is not None:
                            proc_mem = p.usedGpuMemory / 2**20
                except Exception:
                    pass
                return float(util), float(mem), proc_mem
            if self.mode == "nvidia-smi":
                out = subprocess.run(
                    ["nvidia-smi", f"--id={self.index}",
                     "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                ).stdout.strip().splitlines()
                if out:
                    u, m = [float(x) for x in out[0].split(",")[:2]]
                    return u, m, None
        except Exception:
            pass
        return None, None, None


# ---------------------------------------------------------------------------
# Resource monitor
# ---------------------------------------------------------------------------
class ResourceMonitor:
    """Samples CPU, RAM, GPU and VRAM of this process (and its child processes)."""

    def __init__(self, device=None, interval=RESOURCE_SAMPLING_INTERVAL_S):
        self.device = device
        self.interval = float(interval)
        self.samples = []
        self.notes = []
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.use_gpu = _is_cuda(device)
        self.gpu = _GpuProbe(device) if self.use_gpu else None

    # -- CPU bookkeeping -------------------------------------------------
    def _proc_cpu(self, p):
        t = p.cpu_times()
        return float(t.user + t.system)

    def _children(self):
        try:
            return self.proc.children(recursive=True)
        except Exception:
            return []

    def _sample(self):
        rec = {"t": time.perf_counter()}
        if psutil is not None:
            try:
                rec["cpu"] = self.proc.cpu_percent(None)
                rss = self.proc.memory_info().rss
                for c in self._children():
                    try:
                        if c.pid not in self._child_seen:
                            c.cpu_percent(None)
                            self._child_seen.add(c.pid)
                            self._child_cpu_start.setdefault(c.pid, self._proc_cpu(c))
                        rec["cpu"] += c.cpu_percent(None)
                        rss += c.memory_info().rss
                        self._child_cpu_last[c.pid] = self._proc_cpu(c)
                    except Exception:
                        pass
                rec["rss_mb"] = rss / 2**20
                rec["sys_ram_used_mb"] = psutil.virtual_memory().used / 2**20
            except Exception as exc:
                self.notes.append(f"psutil sample: {exc}")
        if self.gpu is not None:
            util, mem, pmem = self.gpu.read()
            rec["gpu_util"] = util
            rec["vram_dev_mb"] = mem
            rec["vram_proc_mb"] = pmem
        with self._lock:
            self.samples.append(rec)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self.t0 = time.perf_counter()
        torch = _torch()
        if self.use_gpu and torch is not None:
            try:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            except Exception as exc:
                self.notes.append(f"torch peak reset: {exc}")
        if psutil is not None:
            self.proc = psutil.Process()
            self.cpu0 = self._proc_cpu(self.proc)
            self.proc.cpu_percent(None)
            self._child_seen = set()
            self._child_cpu_start = {}
            self._child_cpu_last = {}
            for c in self._children():
                try:
                    c.cpu_percent(None)
                    self._child_seen.add(c.pid)
                    v = self._proc_cpu(c)
                    self._child_cpu_start[c.pid] = v
                    self._child_cpu_last[c.pid] = v
                except Exception:
                    pass
        else:
            self.notes.append("psutil not installed: CPU/RAM not measured (pip install psutil)")
        self._initial = {}
        if psutil is not None:
            try:
                self._initial["rss_mb"] = self.proc.memory_info().rss / 2**20
            except Exception:
                pass
        if self.gpu is not None:
            u, m, p = self.gpu.read()
            self._initial.update({"gpu_util": u, "vram_dev_mb": m, "vram_proc_mb": p})
        self._thread = threading.Thread(target=self._loop, name="resource-monitor", daemon=True)
        self._thread.start()

    def stop(self):
        torch = _torch()
        if self.use_gpu and torch is not None:
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        wall = time.perf_counter() - self.t0
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._sample()                         # final sample at the end of training
        res = {"Resource_Samples": len(self.samples)}
        n_cores = psutil.cpu_count(logical=True) if psutil is not None else os.cpu_count()
        res["CPU_Logical_Cores"] = n_cores
        if psutil is not None:
            cpu_s = self._proc_cpu(self.proc) - self.cpu0
            for pid, last in self._child_cpu_last.items():
                cpu_s += max(0.0, last - self._child_cpu_start.get(pid, last))
            cpu_avg = 100.0 * cpu_s / wall if wall > 0 else None
            timed = [s["cpu"] for s in self.samples[:-1] if "cpu" in s]
            cpu_max = max(timed) if timed else cpu_avg
            if cpu_max is not None and cpu_avg is not None:
                cpu_max = max(cpu_max, cpu_avg)
            if wall < MIN_RELIABLE_CPU_WALL_S:
                cpu_avg = cpu_max = None
                self.notes.append(
                    f"training lasted {wall:.3f}s: too short for a reliable CPU-utilisation "
                    f"measurement (CPU clock resolution ~10 ms), CPU left empty")
            rss = [s["rss_mb"] for s in self.samples if "rss_mb" in s]
            if "rss_mb" in self._initial:
                rss.append(self._initial["rss_mb"])
            sys_ram = [s["sys_ram_used_mb"] for s in self.samples if "sys_ram_used_mb" in s]
            res.update({
                "CPU_Time_s": cpu_s,
                "CPU_avg_pct_of_1core": cpu_avg,
                "CPU_max_pct_of_1core": cpu_max,
                "CPU_avg_pct_of_machine": cpu_avg / n_cores if cpu_avg is not None and n_cores else None,
                "CPU_max_pct_of_machine": cpu_max / n_cores if cpu_max is not None and n_cores else None,
                "RAM_process_avg_MB": float(np.mean(rss)) if rss else None,
                "RAM_process_max_MB": float(np.max(rss)) if rss else None,
                "RAM_system_used_max_MB": float(np.max(sys_ram)) if sys_ram else None,
            })
        if self.gpu is not None:
            gu = [s["gpu_util"] for s in self.samples if s.get("gpu_util") is not None]
            vd = [s["vram_dev_mb"] for s in self.samples if s.get("vram_dev_mb") is not None]
            vp = [s["vram_proc_mb"] for s in self.samples if s.get("vram_proc_mb") is not None]
            res.update({
                "GPU_Name": self.gpu.name,
                "GPU_Probe": self.gpu.mode,
                "GPU_util_avg_pct": float(np.mean(gu)) if gu else None,
                "GPU_util_max_pct": float(np.max(gu)) if gu else None,
                "VRAM_device_used_max_MB": float(np.max(vd)) if vd else None,
                "VRAM_process_max_MB": float(np.max(vp)) if vp else None,
            })
            if torch is not None:
                try:
                    res["Torch_max_allocated_MB"] = torch.cuda.max_memory_allocated(self.device) / 2**20
                    res["Torch_max_reserved_MB"] = torch.cuda.max_memory_reserved(self.device) / 2**20
                except Exception as exc:
                    self.notes.append(f"torch memory: {exc}")
            self.notes.extend(self.gpu.notes)
        else:
            res["GPU_Name"] = "not used (CPU)"
        if len(self.samples) <= 1 and wall >= MIN_RELIABLE_CPU_WALL_S:
            self.notes.append(
                "training shorter than the sampling interval: CPU average is exact "
                "(CPU-time / wall-time), peak values are from start/end samples only"
            )
        res["Resource_Notes"] = "; ".join(dict.fromkeys(self.notes)) or None
        return res


class TrainingPhase:
    """Context manager: wall-clock time + date/time + resources of a training call."""

    def __init__(self, run, device=None, label="final_training"):
        self.run = run
        self.device = device
        self.label = label
        self.result = {}

    def __enter__(self):
        _pop_train_info()
        self.monitor = ResourceMonitor(self.device)
        self.start_dt = _now()
        self.monitor.start()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        torch = _torch()
        if _is_cuda(self.device) and torch is not None:
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        seconds = time.perf_counter() - self.t0
        end_dt = _now()
        res = self.monitor.stop()
        self.result = {
            "Training_Start": _iso(self.start_dt),
            "Training_End": _iso(end_dt),
            "Training_Time_s": seconds,
            "Training_Time_min": seconds / 60.0,
            "Device": str(self.device) if self.device is not None else "cpu",
        }
        self.result.update(_pop_train_info())
        self.result.update(res)
        if exc_type is not None:
            self.result["Training_Error"] = f"{exc_type.__name__}: {exc}"
        return False

    @property
    def seconds(self):
        return self.result.get("Training_Time_s", float("nan"))


# ---------------------------------------------------------------------------
# The run object
# ---------------------------------------------------------------------------
class Run:
    def __init__(self, script_file, module_globals=None):
        self.script_path = Path(script_file).resolve()
        self.stem = self.script_path.stem
        self.base_dir = self.script_path.parent
        self.root = self.base_dir                 # outputs are saved next to the script (no extra folder)
        out_stem = self.stem                      # output files are named after the script (model name)
        self.csv_path = self.root / f"{out_stem}.csv"
        self.txt_path = self.root / f"{out_stem}.txt"
        self.dirs = {"models": self.root / "saved_models"}
        self.globals = module_globals or {}
        self.model, self.family, self.variant, self.selection_metric = identify_script(self.stem)
        self.original_label = (self.globals.get("MODEL_DISPLAY_NAME")
                               or self.globals.get("MODEL_LABEL")
                               or self.model)
        self.is_16h = self.variant == "16h"
        self.eval_hours = DAYTIME_HOURS_16H if self.is_16h else list(range(24))
        self.df_2026 = None
        self.test_df = None
        self.split_counts = {}
        self.data_load_time = None
        self.records = []
        self.cur = None
        self.status = "RUNNING"
        self.errors = []
        self.warning_count = 0
        self.start_dt = _now()
        self.t_script0 = time.perf_counter()
        self._setup_logging()
        self._log_header()

    # -- logging ---------------------------------------------------------
    def _setup_logging(self):
        self.log_lines = []                       # the log is written inside the TXT output
        self.logger = logging.getLogger(f"temporal2026.{self.stem}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        for h in list(self.logger.handlers):
            self.logger.removeHandler(h)
        run_lines = self.log_lines

        class _ListHandler(logging.Handler):
            def emit(self, record):
                run_lines.append(self.format(record))

        fh = _ListHandler()
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
        self.logger.addHandler(fh)
        original_showwarning = warnings.showwarning
        run = self

        def _showwarning(message, category, filename, lineno, file=None, line=None):
            run.warning_count += 1
            scen = run.cur["Scenario"] if run.cur else "-"
            run.logger.warning(f"[{scen}] {category.__name__}: {message} ({Path(filename).name}:{lineno})")
            original_showwarning(message, category, filename, lineno, file, line)

        warnings.showwarning = _showwarning

    def log(self, msg, level=logging.INFO):
        self.logger.log(level, msg)

    def _log_header(self):
        torch = _torch()
        lines = [
            "=" * 78,
            "2026 TEMPORAL TEST RUN (separate from the validated campaign)",
            f"Script            : {self.script_path.name}",
            f"Model / variant   : {self.model} / {self.variant}   (label in script: {self.original_label})",
            f"Selection metric  : {self.selection_metric} on validation (unchanged)",
            f"Seed              : {SEED}",
            f"Data cutoff       : development data < {CUTOFF_DATE}; external test >= {CUTOFF_DATE}",
            f"Start             : {_iso(self.start_dt)}",
            f"Host / OS         : {platform.node()} / {platform.platform()}",
            f"Python            : {sys.version.split()[0]}",
            f"numpy / pandas    : {np.__version__} / {pd.__version__}",
        ]
        try:
            import sklearn
            lines.append(f"scikit-learn      : {sklearn.__version__}")
        except Exception:
            pass
        if torch is not None and self.family == "DL":
            cuda = torch.cuda.is_available()
            lines.append(f"torch             : {torch.__version__} (CUDA available: {cuda})")
            if cuda:
                lines.append(f"GPU               : {torch.cuda.get_device_name(0)}")
        if psutil is not None:
            lines.append(f"CPU cores (logical): {psutil.cpu_count(logical=True)}; "
                         f"RAM total: {psutil.virtual_memory().total / 2**30:.1f} GB")
        else:
            lines.append("psutil NOT installed -> CPU/RAM monitoring disabled (pip install psutil)")
        lines.append("=" * 78)
        for line in lines:
            self.log(line)

    # -- data --------------------------------------------------------------
    def load_data(self, load_fn, input_path, *args, **kwargs):
        """Return ONLY the pre-2026 data; the 2026 data are kept in self.df_2026.

        The unchanged load_and_preprocess_data() is called twice. Each call sees
        only the raw Excel rows of one period (the rows are selected on date_UTC
        right after reading, i.e. before any quality-control step), so each period
        is pre-processed on its own with exactly the same rules.
        """
        t0 = time.perf_counter()
        original_read_excel = pd.read_excel
        full = original_read_excel(input_path)
        date_col = next(c for c in full.columns if str(c).strip() == "date_UTC")
        stamps = pd.to_datetime(full[date_col])
        cutoff = pd.Timestamp(CUTOFF_DATE)

        def _reader(mask):
            return lambda *a, **k: full.loc[mask].reset_index(drop=True).copy()

        try:
            pd.read_excel = _reader(stamps < cutoff)
            df_dev = load_fn(input_path, *args, **kwargs)
            pd.read_excel = _reader(stamps >= cutoff)
            df_26 = load_fn(input_path, *args, **kwargs)
        finally:
            pd.read_excel = original_read_excel
        self.data_load_time = time.perf_counter() - t0
        if len(df_dev) and pd.to_datetime(df_dev["date_UTC"]).max() >= cutoff:
            raise RuntimeError("Development data contain timestamps after the cutoff.")
        if len(df_26) and pd.to_datetime(df_26["date_UTC"]).min() < cutoff:
            raise RuntimeError("2026 test data contain timestamps before the cutoff.")
        self.df_2026 = df_26
        self.dev_dates = (str(df_dev["date"].min()), str(df_dev["date"].max()), int(df_dev["date"].nunique()))
        days26 = self._complete_days(df_26)
        self.test2026_days = days26
        self.log(f"Data loaded in {self.data_load_time:.2f}s | development: {self.dev_dates[2]} days "
                 f"({self.dev_dates[0]} .. {self.dev_dates[1]}) | 2026 external test: {len(days26)} complete days")
        if days26:
            months = pd.Series(pd.to_datetime(days26)).dt.strftime("%Y-%m").value_counts().sort_index()
            self.log("2026 test days per month: " + ", ".join(f"{m}: {n}" for m, n in months.items()))
            self.log("2026 test dates: " + ", ".join(str(d) for d in days26))
        else:
            self.log("No complete 2026 day is available: the 2026 test will be skipped.", logging.WARNING)
        return df_dev

    def _complete_days(self, df):
        if df is None or not len(df):
            return []
        sub = df[df["hour"].isin(self.eval_hours)]
        counts = sub.groupby("date").size()
        return sorted(counts[counts == len(self.eval_hours)].index)

    @property
    def has_2026(self):
        return bool(getattr(self, "test2026_days", []))

    def set_splits(self, train_df, val_df, test_df):
        self.test_df = test_df
        self.split_counts = {
            "N_Train_Days": int(train_df["date"].nunique()),
            "N_Validation_Days": int(val_df["date"].nunique()),
            "N_Test10_Days": int(test_df["date"].nunique()),
            "N_Test2026_Days": len(getattr(self, "test2026_days", [])),
        }
        self.log("Split (unchanged method, pre-2026 data only): "
                 + ", ".join(f"{k}={v}" for k, v in self.split_counts.items()))

    # -- per-scenario bookkeeping -----------------------------------------
    def begin_scenario(self, scenario):
        self.cur = {"Scenario": scenario, "_t0": time.perf_counter(), "Data_Prep_Time_s": 0.0}
        self.log("-" * 78)
        self.log(f"Scenario {scenario}: started")

    def note_grid(self, total_seconds, n_experiments):
        if self.cur is None:
            return
        self.cur["Grid_Total_Time_s"] = float(total_seconds)
        self.cur["Grid_N_Experiments"] = int(n_experiments)
        self.log(f"Scenario {self.cur['Scenario']}: grid search finished, {n_experiments} experiments "
                 f"in {total_seconds:.1f}s")

    def note_data_prep(self, seconds):
        if self.cur is not None:
            self.cur["Data_Prep_Time_s"] = self.cur.get("Data_Prep_Time_s", 0.0) + float(seconds)

    def training_phase(self, device=None):
        return TrainingPhase(self, device=device)

    def store_final(self, model=None, scalers=None, training=None, test10_time=None,
                    test2026_metrics=None, test2026_pred=None, test2026_true=None,
                    test2026_time=None, final_training_data="train",
                    training_source="final retraining from scratch with the selected hyperparameters"):
        if self.cur is None:
            return
        tr = dict(training.result) if training is not None else {}
        self.cur.update(tr)
        self.cur["Final_Training_Data"] = final_training_data
        self.cur["Training_Source"] = training_source
        self.cur["Test10_Prediction_Time_s"] = _to_float(test10_time)
        self.cur["Test2026_Prediction_Time_s"] = _to_float(test2026_time)
        self.cur["_test2026_metrics"] = _clean_metrics(test2026_metrics)
        self.cur["_test2026_pred"] = None if test2026_pred is None else np.asarray(test2026_pred, float).reshape(-1)
        self.cur["_test2026_true"] = None if test2026_true is None else np.asarray(test2026_true, float).reshape(-1)
        if SAVE_MODELS and model is not None:
            self.dirs["models"].mkdir(exist_ok=True)
            self.cur["Model_File"] = self._save_model(model, scalers)

    def _save_model(self, model, scalers):
        scen = self.cur["Scenario"]
        try:
            import joblib
            torch = _torch()
            if torch is not None and isinstance(model, torch.nn.Module):
                path = self.dirs["models"] / f"{self.stem}__{scen}.pt"
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(state, path)
                if scalers is not None:
                    joblib.dump({"scaler_X": scalers[0], "scaler_y": scalers[1]},
                                self.dirs["models"] / f"{self.stem}__{scen}__scalers.joblib")
            else:
                path = self.dirs["models"] / f"{self.stem}__{scen}.joblib"
                payload = {"model": model}
                if scalers is not None:
                    payload.update({"scaler_X": scalers[0], "scaler_y": scalers[1]})
                joblib.dump(payload, path, compress=3)
            return str(path.relative_to(self.root))
        except Exception as exc:
            self.log(f"Scenario {scen}: model could not be saved: {exc}", logging.WARNING)
            return None

    def record(self, requested_features, training_features, hyperparameters, validation_metrics,
               test10_metrics, avg_grid_time=None, test10_true=None, test10_pred=None,
               test10_frame=None, best_epochs_grid=None, best_val_loss_grid=None):
        if self.cur is None:
            raise RuntimeError("record() called outside a scenario")
        cur = self.cur
        scen = cur["Scenario"]
        hp = hyperparameters
        if isinstance(hp, str):
            try:
                hp = json.loads(hp)
            except Exception:
                hp = {"raw": hp}
        hp = _jsonable(dict(hp or {}))
        row = {
            "Script": self.script_path.name,
            "Model": self.model,
            "Variant": self.variant,
            "Family": self.family,
            "Model_Label_In_Script": self.original_label,
            "Scenario": scen,
            "Requested_Features": json.dumps(list(requested_features)),
            "Training_Features": json.dumps(list(training_features or requested_features)),
            "Seed": SEED,
            "Data_Cutoff": CUTOFF_DATE,
            "Selection_Metric": self.selection_metric,
            **self.split_counts,
            "Test2026_Dates": ";".join(str(d) for d in getattr(self, "test2026_days", [])),
            "Best_Hyperparameters": json.dumps(hp, sort_keys=True),
        }
        for k, v in hp.items():
            row[f"Hyperparameter_{k}"] = v
        row["Grid_N_Experiments"] = cur.get("Grid_N_Experiments")
        row["Grid_Avg_Time_Per_Experiment_s"] = _to_float(avg_grid_time)
        row["Grid_Total_Time_s"] = cur.get("Grid_Total_Time_s")
        row["Data_Load_Time_s"] = self.data_load_time
        row["Data_Prep_Time_s"] = cur.get("Data_Prep_Time_s")
        for key in ("Final_Training_Data", "Training_Source", "Device", "Training_Start", "Training_End",
                    "Training_Time_s", "Training_Time_min", "Epochs_Run", "Max_Epochs",
                    "Early_Stopping_Triggered", "Early_Stopping_Epoch", "Early_Stopping_Patience",
                    "Best_Epoch", "Best_Validation_Loss"):
            row[key] = cur.get(key)
        if row["Best_Validation_Loss"] is None and best_val_loss_grid is not None:
            row["Best_Validation_Loss"] = _to_float(best_val_loss_grid)
        if self.family == "ML":
            row["Epochs_Run"] = "not_applicable"            # ML models have no epochs
            row["Early_Stopping_Triggered"] = "not_applicable"
        row["Test10_Prediction_Time_s"] = cur.get("Test10_Prediction_Time_s")
        row["Test2026_Prediction_Time_s"] = cur.get("Test2026_Prediction_Time_s")
        tr = cur.get("Training_Time_s")
        t10 = cur.get("Test10_Prediction_Time_s")
        row["Final_Train_Plus_Test10_Time_s"] = (tr + t10) if (tr is not None and t10 is not None) else None
        for key in ("CPU_Logical_Cores", "CPU_Time_s", "CPU_avg_pct_of_1core", "CPU_max_pct_of_1core",
                    "CPU_avg_pct_of_machine", "CPU_max_pct_of_machine", "RAM_process_avg_MB",
                    "RAM_process_max_MB", "RAM_system_used_max_MB", "GPU_Name", "GPU_Probe",
                    "GPU_util_avg_pct", "GPU_util_max_pct", "VRAM_device_used_max_MB",
                    "VRAM_process_max_MB", "Torch_max_allocated_MB", "Torch_max_reserved_MB",
                    "Resource_Samples", "Resource_Notes", "Training_Error"):
            row[key] = cur.get(key)
        for k, v in _clean_metrics(validation_metrics).items():
            row[f"Validation_{k}"] = v
        for k, v in _clean_metrics(test10_metrics).items():
            row[f"Test10_{k}"] = v
        for k, v in cur.get("_test2026_metrics", {}).items():
            row[f"Test2026_{k}"] = v
        row["Model_File"] = cur.get("Model_File")
        row["Scenario_Wall_Time_s"] = time.perf_counter() - cur["_t0"]
        row["Status"] = "OK"
        row = self._core_columns_first(row)

        # prediction tables (aligned by date/hour, verified against the data)
        self._add_predictions("test10", scen, self.test_df, test10_true, test10_pred, test10_frame)
        if self.has_2026 and cur.get("_test2026_pred") is not None:
            self._add_predictions("test2026", scen, self.df_2026, cur["_test2026_true"], cur["_test2026_pred"], None)

        self.records.append(row)
        self._log_scenario(row)
        self.cur = None
        return row

    @staticmethod
    def _gb(mb):
        return None if mb is None else float(mb) / 1024.0

    def _core_columns_first(self, row):
        """Requested summary columns first, then test-10% and test-2026 errors, then details."""
        vram = row.get("VRAM_process_max_MB")
        if vram is None:
            vram = row.get("Torch_max_reserved_MB")
        core = {
            "Model": row["Model"],
            "Variant": row["Variant"],
            "Scenario": row["Scenario"],
            "Seed": row["Seed"],
            "Training_Start": row.get("Training_Start"),
            "Training_End": row.get("Training_End"),
            "Training_Time_s": row.get("Training_Time_s"),
            "Epochs": row.get("Epochs_Run"),
            "CPU_mean_percent": row.get("CPU_avg_pct_of_1core"),
            "CPU_max_percent": row.get("CPU_max_pct_of_1core"),
            "RAM_max_GB": self._gb(row.get("RAM_process_max_MB")),
            "GPU_mean_percent": row.get("GPU_util_avg_pct"),
            "GPU_max_percent": row.get("GPU_util_max_pct"),
            "VRAM_max_GB": self._gb(vram),
        }
        for prefix in ("Test10", "Test2026"):
            for m in ("RMSE", "MAE", "MBE", "nRMSE", "nMAE", "nMBE", "R2", "MASE"):
                core[f"{prefix}_{m}"] = row.get(f"{prefix}_{m}")
        rest = {k: v for k, v in row.items() if k not in core}
        core.update(rest)
        return core

    def _frame(self, df):
        days = self._complete_days(df)
        sub = df[df["date"].isin(days) & df["hour"].isin(self.eval_hours)]
        sub = sub.sort_values(["date", "hour"]).reset_index(drop=True)
        date = pd.to_datetime(sub["date"])
        return pd.DataFrame({
            "datetime": (date + pd.to_timedelta(sub["hour"].astype(int), unit="h")).dt.strftime("%Y-%m-%d %H:%M:%S"),
            "date": date.dt.strftime("%Y-%m-%d"),
            "hour": sub["hour"].astype(int).to_numpy(),
            "_target_in_data": sub[TARGET].to_numpy(dtype=float),
        })

    def _add_predictions(self, which, scen, df, true, pred, frame):
        if pred is None:
            return
        pred = np.asarray(pred, float).reshape(-1)
        true = None if true is None else np.asarray(true, float).reshape(-1)
        attr = f"_pred_{which}"
        table = getattr(self, attr, None)
        if table is None:
            base = self._frame(df) if df is not None else None
            if frame is not None and (base is None or len(base) != len(pred)):
                base = frame.copy()
                base = base.rename(columns={"timestamp": "datetime"})
                if TARGET in base.columns:
                    base["_target_in_data"] = base[TARGET].to_numpy(dtype=float)
                    base = base.drop(columns=[TARGET])
            if base is None or len(base) != len(pred):
                self.log(f"[{scen}] {which}: could not align {len(pred)} predictions with "
                         f"{0 if base is None else len(base)} timestamps", logging.WARNING)
                base = pd.DataFrame({"row": np.arange(len(pred))})
            if true is not None and "_target_in_data" in base.columns:
                if not np.allclose(base["_target_in_data"].to_numpy(), true, atol=1e-3, rtol=1e-6):
                    self.log(f"[{scen}] {which}: actual values returned by the model pipeline differ "
                             f"from the data at the same timestamps (alignment check failed)", logging.WARNING)
            base = base.drop(columns=[c for c in ["_target_in_data"] if c in base.columns])
            base[TARGET] = true if true is not None else np.nan
            table = base
        else:
            if true is not None and not np.allclose(table[TARGET].to_numpy(dtype=float), true, atol=1e-6, rtol=1e-9, equal_nan=True):
                self.log(f"[{scen}] {which}: actual values differ from scenario F0 (check alignment)", logging.WARNING)
        table[f"forecast_power_{scen}"] = pred
        setattr(self, attr, table)

    def _log_scenario(self, row):
        f = lambda v, d=3: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
        s = row["Scenario"]
        self.log(f"Scenario {s}: requested features {row['Requested_Features']}")
        self.log(f"Scenario {s}: selected hyperparameters {row['Best_Hyperparameters']}")
        self.log(f"Scenario {s}: grid {f(row['Grid_N_Experiments'])} experiments, avg {f(row['Grid_Avg_Time_Per_Experiment_s'])}s, "
                 f"total {f(row['Grid_Total_Time_s'], 1)}s")
        self.log(f"Scenario {s}: training ({row['Training_Source']}, data: {row['Final_Training_Data']}) "
                 f"start {row['Training_Start']} end {row['Training_End']} = {f(row['Training_Time_s'])}s "
                 f"({f(row['Training_Time_min'])} min) on {row['Device']}")
        if self.family == "DL":
            self.log(f"Scenario {s}: epochs run {f(row['Epochs_Run'])}/{f(row['Max_Epochs'])}, early stopping "
                     f"{'YES at epoch ' + str(row['Early_Stopping_Epoch']) if row['Early_Stopping_Triggered'] else 'NO'}, "
                     f"best epoch {f(row['Best_Epoch'])}, best val loss {f(row['Best_Validation_Loss'], 6)}")
        self.log(f"Scenario {s}: resources CPU avg/max {f(row['CPU_avg_pct_of_1core'], 1)}/{f(row['CPU_max_pct_of_1core'], 1)} % (of 1 core), "
                 f"RAM max {f(row['RAM_process_max_MB'], 1)} MB, GPU avg/max {f(row['GPU_util_avg_pct'], 1)}/{f(row['GPU_util_max_pct'], 1)} %, "
                 f"VRAM max (device) {f(row['VRAM_device_used_max_MB'], 1)} MB, torch max allocated {f(row['Torch_max_allocated_MB'], 1)} MB, "
                 f"samples {row['Resource_Samples']}")
        if row.get("Resource_Notes"):
            self.log(f"Scenario {s}: resource notes: {row['Resource_Notes']}")
        self.log(f"Scenario {s}: prediction time test10 {f(row['Test10_Prediction_Time_s'], 4)}s, "
                 f"test2026 {f(row['Test2026_Prediction_Time_s'], 4)}s, data prep {f(row['Data_Prep_Time_s'], 3)}s")
        for prefix in ("Validation", "Test10", "Test2026"):
            parts = [f"{k[len(prefix) + 1:]}={row[k]:.4f}" for k in row
                     if k.startswith(prefix + "_") and isinstance(row[k], float)
                     and k[len(prefix) + 1:] in ("RMSE", "MAE", "MBE", "nRMSE", "nMAE", "nMBE", "R2", "MASE")]
            self.log(f"Scenario {s}: {prefix:<10} " + ", ".join(parts))
        if row.get("Model_File"):
            self.log(f"Scenario {s}: final model saved to {row['Model_File']}")

    # -- outputs ---------------------------------------------------------
    def _summary_df(self):
        df = pd.DataFrame(self.records)
        return df

    def _training_code(self):
        out = {}
        for name in ("train_and_validate", "_silent_train", "train_quietly", "create_model", "build_model",
                     "_build_model", "build_parameter_grid", "build_valid_xgb_grid", "build_valid_svr_grid",
                     "iter_grid_configs", "_iter_grid", "make_loaders", "_make_train_loader",
                     "postprocess_predictions", "apply_prediction_rules"):
            obj = self.globals.get(name)
            if callable(obj):
                try:
                    out[name] = inspect.getsource(obj)
                except Exception:
                    pass
        return out

    def _settings(self):
        g = self.globals
        keys = ("MODEL_KIND", "MODEL_VARIANT", "SCRIPT_VARIANT", "SEQUENCE_LENGTH", "USE_16_HOUR_DATA",
                "HISTORICAL_IRRADIANCE", "FINAL_TRAIN_WITH_VALIDATION", "CLIP_NEGATIVE_PREDICTIONS",
                "MASK_NIGHT_HOURS", "NIGHT_HOURS", "GRID_CONFIG", "GRID_BATCH_SIZES", "FEATURE_SCENARIOS")
        return {k: _jsonable(g[k]) for k in keys if k in g}

    def write_outputs(self):
        """ONE CSV + ONE TXT for this script (new names, new folder)."""
        summary = self._summary_df()
        parts = []
        if len(summary):
            s = summary.copy()
            s.insert(0, "record_type", "scenario_summary")
            parts.append(s)
        for which in ("test10", "test2026"):
            t = getattr(self, f"_pred_{which}", None)
            if t is not None:
                t = t.copy()
                t.insert(0, "record_type", f"{which}_prediction")
                parts.append(t)
        if parts:
            _atomic_to_csv(pd.concat(parts, ignore_index=True, sort=False), self.csv_path)
        _atomic_write_text(self.txt_path, self._text_report(summary))

    def _training_settings_text(self):
        L = ["", "=" * 78, "SETTINGS NEEDED TO REBUILD THE SELECTED FINAL MODEL", "=" * 78,
             f"Seed: {SEED} (set_all_seeds(42) as in the validated campaign)",
             f"Development data: < {CUTOFF_DATE}"
             + (f" ({self.dev_dates[2]} days, {self.dev_dates[0]} .. {self.dev_dates[1]})" if hasattr(self, "dev_dates") else ""),
             "Split: " + ", ".join(f"{k}={v}" for k, v in self.split_counts.items()),
             "Selected hyperparameters per scenario: see the 'Selected hyperparameters' lines above "
             "and the Best_Hyperparameters / Hyperparameter_* columns of the CSV.",
             "Script settings: " + json.dumps(self._settings(), default=str)]
        code = self._training_code()
        if code:
            L += ["", "Training / model / grid code used (verbatim from the script):"]
            for name, src in code.items():
                L += ["", f"--- {name} ---", src.rstrip()]
        return L

    def _text_report(self, summary):
        f = lambda v, d=4: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
        L = ["=" * 78,
             "2026 TEMPORAL TEST RUN",
             f"Script  : {self.script_path.name}",
             f"Model   : {self.model}   Variant: {self.variant}   (label in script: {self.original_label})",
             f"Seed    : {SEED}    Selection metric: {self.selection_metric} (validation)",
             f"Data    : development < {CUTOFF_DATE} ; external temporal test >= {CUTOFF_DATE}",
             f"Split   : " + ", ".join(f"{k}={v}" for k, v in self.split_counts.items()),
             f"2026 test dates ({len(getattr(self, 'test2026_days', []))}): "
             + ", ".join(str(d) for d in getattr(self, "test2026_days", [])),
             f"Status  : {self.status}",
             "=" * 78]
        for r in self.records:
            L += ["", "-" * 78, f"Scenario {r['Scenario']}   features: {r['Requested_Features']}",
                  f"  Selected hyperparameters : {r['Best_Hyperparameters']}",
                  f"  Grid search              : {f(r['Grid_N_Experiments'])} experiments, average {f(r['Grid_Avg_Time_Per_Experiment_s'])} s per experiment, total {f(r['Grid_Total_Time_s'], 3)} s",
                  f"  Final model              : {r['Training_Source']} (training data: {r['Final_Training_Data']})",
                  f"  TRAINING TIME (final model, before testing): {f(r['Training_Time_s'])} s = {f(r['Training_Time_min'])} min",
                  f"  Training start / end     : {r['Training_Start']}  ->  {r['Training_End']}   device: {r['Device']}"]
            if self.family == "DL":
                es = f"YES, stopped at epoch {r['Early_Stopping_Epoch']}" if r["Early_Stopping_Triggered"] else "NO"
                L.append(f"  Epochs executed          : {f(r['Epochs_Run'])} of max {f(r['Max_Epochs'])}; early stopping {es} "
                         f"(patience {f(r.get('Early_Stopping_Patience'))}); best epoch {f(r['Best_Epoch'])}; best val loss {f(r['Best_Validation_Loss'], 6)}")
            L += [f"  Test time                : test 10% {f(r['Test10_Prediction_Time_s'])} s ; test 2026 {f(r['Test2026_Prediction_Time_s'])} s ; data preparation {f(r['Data_Prep_Time_s'])} s",
                  f"  Resources (training)     : CPU avg/max {f(r['CPU_avg_pct_of_1core'], 1)} / {f(r['CPU_max_pct_of_1core'], 1)} % of one core "
                  f"({f(r['CPU_avg_pct_of_machine'], 1)} / {f(r['CPU_max_pct_of_machine'], 1)} % of machine); RAM avg/max {f(r['RAM_process_avg_MB'], 1)} / {f(r['RAM_process_max_MB'], 1)} MB",
                  f"                             GPU {r.get('GPU_Name')}: util avg/max {f(r['GPU_util_avg_pct'], 1)} / {f(r['GPU_util_max_pct'], 1)} %; VRAM max device {f(r['VRAM_device_used_max_MB'], 1)} MB, "
                  f"process {f(r['VRAM_process_max_MB'], 1)} MB; torch max allocated {f(r['Torch_max_allocated_MB'], 1)} MB ({r['Resource_Samples']} samples)"]
            if r.get("Resource_Notes"):
                L.append(f"  Resource notes           : {r['Resource_Notes']}")
            L.append(f"  {'Errors':<10}{'RMSE':>10}{'MAE':>10}{'MBE':>10}{'nRMSE':>10}{'nMAE':>10}{'nMBE':>10}{'R2':>9}")
            for p in ("Validation", "Test10", "Test2026"):
                L.append(f"  {p:<10}" + "".join(
                    f"{f(r.get(f'{p}_{m}'), 4 if m.startswith('n') or m == 'R2' else 2):>{9 if m == 'R2' else 10}}"
                    for m in ("RMSE", "MAE", "MBE", "nRMSE", "nMAE", "nMBE", "R2")))
        L += self._training_settings_text()
        for which, title in (("test10", "TEST (10%) PREDICTIONS"), ("test2026", "2026 TEMPORAL TEST PREDICTIONS")):
            t = getattr(self, f"_pred_{which}", None)
            if t is not None:
                L += ["", "=" * 78, title, "=" * 78, t.to_csv(index=False)]
        log_text = "\n".join(self.log_lines)
        L += ["", "=" * 78, "EXECUTION LOG (warnings / errors included)", "=" * 78, log_text]
        return "\n".join(L) + "\n"

    def finalize(self, status="OK"):
        self.status = status
        total = time.perf_counter() - self.t_script0
        self.log("=" * 78)
        self.log(f"Finished with status {status} in {total:.1f}s ({total / 60:.1f} min); "
                 f"warnings logged: {self.warning_count}")
        self.log(f"Outputs: {self.csv_path.name} and {self.txt_path.name}")
        self.write_outputs()


# ---------------------------------------------------------------------------
# Entry point wrapper
# ---------------------------------------------------------------------------
def run_main(main_fn, script_file):
    """Create the Run, execute the unchanged main(), log any error, write outputs."""
    global RUN
    RUN = Run(script_file, module_globals=main_fn.__globals__)
    try:
        main_fn()
    except BaseException as exc:
        RUN.status = "FAILED"
        RUN.errors.append(f"{type(exc).__name__}: {exc}")
        scen = RUN.cur["Scenario"] if RUN.cur else "-"
        RUN.log(f"ERROR during scenario {scen}: {type(exc).__name__}: {exc}", logging.ERROR)
        RUN.log(traceback.format_exc(), logging.ERROR)
        try:
            RUN.finalize(status=f"FAILED (completed scenarios: {len(RUN.records)})")
        except Exception as exc2:
            RUN.log(f"could not write partial outputs: {exc2}", logging.ERROR)
        raise
    RUN.finalize(status="OK")
    print(f"\n[2026 temporal test] outputs written to:\n  {RUN.csv_path}\n  {RUN.txt_path}")


c26 = sys.modules[__name__]  # [2026 temporal test] the additions above are used as c26.*
# =============================================================================




# ============================================================
# PatchTST for PV Power Forecasting - Historical Irradiance
# Vectorized Channel Version
# ------------------------------------------------------------
# Train/validation:
#   uses tilted_rad_cittadella_filled
#
# Final test:
#   tilted_rad_cittadella_filled is replaced by G_tilted_HDKR_forecast
#
# Speed change:
#   The original PVPatchTST.forward looped over features:
#       for c in range(F):
#           encoder(channel c)
#
#   This version moves channels into the batch dimension:
#       (B, L, F) -> (B, F, L) -> (B*F, L)
#
#   So all feature channels are passed through patch embedding and Transformer
#   encoder in one call.
#
# Input : (batch, 24, num_features)
# Output: (batch, 24)
# ============================================================


def set_all_seeds(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_all_seeds(42)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


g = torch.Generator()
g.manual_seed(42)


class Logger(object):
    def __init__(self, filename="patchtst_historical_irradiance_vectorized.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def make_safe_features_name(features, max_len=150):
    features_str = "_".join(features)
    safe_str = "".join(c if c.isalnum() or c == "_" else "_" for c in features_str)
    return safe_str[:max_len]


# ============================================================
# PatchTST Architecture
# ============================================================

class PatchEmbedding(nn.Module):
    """
    Splits a univariate sequence of length seq_len into non-overlapping patches,
    then projects each patch to d_model dimensions.

    seq_len   = 24
    patch_len = 4 -> num_patches = 6
    patch_len = 6 -> num_patches = 4
    patch_len = 8 -> num_patches = 3
    """

    def __init__(self, seq_len, patch_len, d_model, dropout=0.1):
        super().__init__()

        assert seq_len % patch_len == 0, (
            f"seq_len ({seq_len}) must be divisible by patch_len ({patch_len})"
        )

        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len

        self.proj = nn.Linear(patch_len, d_model)

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, seq_len), where B can also be B*num_features
        B, L = x.shape

        # (B, seq_len) -> (B, num_patches, patch_len)
        x = x.reshape(B, self.num_patches, self.patch_len)

        # (B, num_patches, patch_len) -> (B, num_patches, d_model)
        x = self.proj(x)

        x = x + self.pos_embed
        return self.dropout(x)


class PatchTSTEncoder(nn.Module):
    """
    Standard pre-norm Transformer encoder applied to patch tokens.
    """

    def __init__(self, d_model, n_heads, num_layers, dim_feedforward, dropout=0.1):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

    def forward(self, x):
        # x: (B, num_patches, d_model)
        return self.encoder(x)


class PVPatchTST(nn.Module):
    """
    PatchTST for 24-hour PV power forecasting.

    Channel-independent PatchTST:
        Same patch embedding and same Transformer encoder are shared across
        all input feature channels.

    Faster implementation:
        Instead of a Python loop over channels:
            for c in range(F):
                x_c = encoder(patch_embed(channel c))

        this implementation uses:
            (B, L, F) -> (B, F, L) -> (B*F, L)

        Therefore all channels are processed in one Transformer call.

    Input : (B, 24, F)
    Output: (B, 24)
    """

    def __init__(
        self,
        num_features,
        seq_len=24,
        patch_len=4,
        d_model=64,
        n_heads=4,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert seq_len % patch_len == 0, "seq_len must be divisible by patch_len"

        self.num_features = num_features
        self.seq_len = seq_len
        self.num_patches = seq_len // patch_len
        self.d_model = d_model

        dim_feedforward = 4 * d_model

        self.patch_embed = PatchEmbedding(seq_len, patch_len, d_model, dropout)
        self.encoder = PatchTSTEncoder(
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_features * self.num_patches * d_model, seq_len),
        )

    def forward(self, src):
        # src: (B, seq_len, num_features)
        B, L, F = src.shape

        if L != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {L}")
        if F != self.num_features:
            raise ValueError(f"Expected num_features={self.num_features}, got {F}")

        # Vectorized channel-independent processing:
        # (B, L, F) -> (B, F, L) -> (B*F, L)
        x = src.permute(0, 2, 1).contiguous().reshape(B * F, L)

        # Patch embedding for all channels at once:
        # (B*F, num_patches, d_model)
        x = self.patch_embed(x)

        # Transformer encoder for all channels at once:
        # (B*F, num_patches, d_model)
        x = self.encoder(x)

        # Restore channel dimension:
        # (B*F, num_patches, d_model) -> (B, F, num_patches, d_model)
        x = x.reshape(B, F, self.num_patches, self.d_model)

        # Head: (B, seq_len)
        out = self.head(x)
        return out


# ============================================================
# Training / validation
# ============================================================

def train_and_validate(model, train_loader, val_loader, epochs=2000, lr=1e-3, device="cpu"):
    criterion = nn.HuberLoss()
    optimizer = torch.optim.NAdam(model.parameters(), lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        cooldown=2,
        threshold=0.0001,
    )

    model.to(device)

    early_stopping_patience = 15
    early_stopping_delta = 0.0001

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    epochs_run = 0

    _c26_best_epoch = None  # [2026 temporal test]
    for epoch in range(epochs):
        epochs_run += 1

        model.train()
        train_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)

        epoch_train_loss = train_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                preds = model(X_batch)
                loss = criterion(preds, y_batch)

                val_loss += loss.item() * X_batch.size(0)

        epoch_val_loss = val_loss / len(val_loader.dataset)
        scheduler.step(epoch_val_loss)

        if (best_val_loss - epoch_val_loss) > early_stopping_delta:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(model.state_dict())
            _c26_best_epoch = epoch + 1  # [2026 temporal test]
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            print(f"      [Early Stopping] Triggered at epoch {epoch + 1}.")
            print(
                f"      Final Epoch -> "
                f"Train Loss: {epoch_train_loss:.6f} | "
                f"Val Loss: {epoch_val_loss:.6f} | "
                f"Best Val Loss: {best_val_loss:.6f}"
            )
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    c26.note_training(  # [2026 temporal test] epochs / early-stopping information
        epochs_run=epochs_run, max_epochs=epochs,
        early_stopped=patience_counter >= early_stopping_patience,
        best_epoch=_c26_best_epoch, best_val_loss=best_val_loss,
        patience=early_stopping_patience,
    )
    return model, epochs_run, best_val_loss


def predict_and_calculate_metrics(model, data_loader, scaler_y, device="cpu"):
    model.to(device)
    model.eval()

    all_preds = []
    all_trues = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)

            preds = model(X_batch).cpu().numpy()

            all_preds.append(preds)
            all_trues.append(y_batch.numpy())

    all_preds = np.concatenate(all_preds)
    all_trues = np.concatenate(all_trues)

    all_preds = scaler_y.inverse_transform(all_preds.reshape(-1, 1)).reshape(-1, 24)
    all_trues = scaler_y.inverse_transform(all_trues.reshape(-1, 1)).reshape(-1, 24)

    all_preds[all_preds < 0] = 0.0

    night_hours = [0, 1, 2, 3, 4, 21, 22, 23]
    all_preds[:, night_hours] = 0.0

    metrics = calculate_metrics(all_trues, all_preds, hours_per_day=24)
    return metrics


# ============================================================
# Main
# ============================================================


# ============================================================
# Eight feature scenarios and concise reporting
# ============================================================
FEATURE_SCENARIOS = {
    'F0': ['G_tilted_HDKR_forecast', 'temp_fore'],
    'F1': ['G_tilted_HDKR_forecast', 'temp_fore', 'sun_elevation', 'sun_azimuth'],
    'F2': ['G_tilted_HDKR_forecast', 'temp_fore', 'total_cloud_cover', 'low_cloud_cover', 'medium_cloud_cover', 'high_cloud_cover'],
    'F3': ['G_tilted_HDKR_forecast', 'temp_fore', 'sun_elevation', 'sun_azimuth', 'total_cloud_cover', 'low_cloud_cover', 'medium_cloud_cover', 'high_cloud_cover'],
}

TARGET = "power_cittadella"
FORECAST_IRRADIANCE = "G_tilted_HDKR_forecast"
HISTORICAL_IRRADIANCE_FEATURE = "tilted_rad_cittadella_filled"
SEQUENCE_LENGTH = 24
HISTORICAL_IRRADIANCE = True
MODEL_VARIANT = 'historical irradiance'
GRID_BATCH_SIZES = [64, 32, 16]


def resolve_input_path(base_dir):
    preferred = base_dir / "Effective cloud with physical model_filtered_update.xlsx"
    if preferred.exists():
        return preferred
    candidates = sorted(
        base_dir.glob("Effective cloud with physical model_filtered_update*.xlsx"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]
    raise FileNotFoundError("Could not find the Excel input workbook in the script directory.")


def scenario_training_features(requested_features):
    if not HISTORICAL_IRRADIANCE:
        return list(requested_features)
    return [
        HISTORICAL_IRRADIANCE_FEATURE if feature == FORECAST_IRRADIANCE else feature
        for feature in requested_features
    ]


def make_test_dataframe(test_df):
    if not HISTORICAL_IRRADIANCE:
        return test_df
    test_copy = test_df.copy()
    test_copy[HISTORICAL_IRRADIANCE_FEATURE] = test_copy[FORECAST_IRRADIANCE]
    return test_copy


def normalize_metrics(metrics):
    normalized = {}
    for key, value in metrics.items():
        normalized[str(key)] = value.item() if isinstance(value, np.generic) else value
    return normalized


def metric_value(metrics, name):
    for key, value in metrics.items():
        if str(key).upper() == name.upper():
            return float(value)
    raise KeyError(f"Metric {name} is not available.")


def predict_with_outputs(model, data_loader, scaler_y, device="cpu"):
    model.to(device)
    model.eval()
    all_preds, all_trues = [], []
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            all_preds.append(model(X_batch).cpu().numpy())
            all_trues.append(y_batch.numpy())
    if not all_preds:
        raise RuntimeError("The data loader produced no samples.")

    all_preds = np.concatenate(all_preds)
    all_trues = np.concatenate(all_trues)
    all_preds = scaler_y.inverse_transform(all_preds.reshape(-1, 1)).reshape(-1, SEQUENCE_LENGTH)
    all_trues = scaler_y.inverse_transform(all_trues.reshape(-1, 1)).reshape(-1, SEQUENCE_LENGTH)
    all_preds[all_preds < 0] = 0.0
    if SEQUENCE_LENGTH == 24:
        all_preds[:, [0, 1, 2, 3, 4, 21, 22, 23]] = 0.0
    metrics = normalize_metrics(calculate_metrics(all_trues, all_preds, hours_per_day=24))
    return metrics, all_preds, all_trues


def make_loaders(train_dataset, val_dataset, batch_size):
    generator = torch.Generator()
    generator.manual_seed(42)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_quietly(model, train_loader, val_loader, epochs, lr, device):
    with redirect_stdout(io.StringIO()):
        return train_and_validate(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            lr=lr,
            device=device,
        )


def iter_grid_configs():
    for patch_len, d_model, n_heads, num_layers, dropout, batch_size, lr in itertools.product(
        [4],
        [32, 64],
        [4, 8],
        [1, 2],
        [0.0, 0.1, 0.2],
        GRID_BATCH_SIZES,
        [0.05, 0.01, 0.005, 0.001, 0.0005],
    ):
        if d_model % n_heads != 0 or SEQUENCE_LENGTH % patch_len != 0:
            continue
        yield {
            "Patch_Len": patch_len,
            "D_Model": d_model,
            "N_Heads": n_heads,
            "Num_Layers": num_layers,
            "Dropout": dropout,
            "Batch_Size": batch_size,
            "LR": lr,
        }


def build_model(num_features, config):
    return PVPatchTST(
        num_features=num_features,
        seq_len=SEQUENCE_LENGTH,
        patch_len=config["Patch_Len"],
        d_model=config["D_Model"],
        n_heads=config["N_Heads"],
        num_layers=config["Num_Layers"],
        dropout=config["Dropout"],
    )


def build_test_time_frame(test_df, expected_points):
    work = test_df.copy()
    date = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    hour = pd.to_numeric(work["hour"], errors="coerce")
    timestamp = date + pd.to_timedelta(hour, unit="h")
    index_df = pd.DataFrame({
        "datetime": timestamp,
        "date": date.dt.strftime("%Y-%m-%d"),
        "hour": hour,
    }).dropna().sort_values("datetime").reset_index(drop=True)
    index_df["hour"] = index_df["hour"].astype(int)
    if SEQUENCE_LENGTH == 16:
        index_df = index_df[index_df["hour"].between(5, 20)].reset_index(drop=True)
    counts = index_df.groupby("date")["hour"].transform("size")
    complete_df = index_df[counts == SEQUENCE_LENGTH].reset_index(drop=True)
    if len(complete_df) == expected_points:
        index_df = complete_df
    elif len(index_df) != expected_points:
        raise ValueError(
            f"Could not align test timestamps: expected {expected_points}, "
            f"found {len(index_df)} ordered and {len(complete_df)} complete points."
        )
    index_df["datetime"] = index_df["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return index_df


def format_metric(name, value):
    precision = 6 if str(name).startswith("n") else 4
    return f"{name}: {float(value):.{precision}f}"


def scenario_report_lines(result):
    lines = [
        "=" * 70,
        f"Scenario: {result['Scenario']}",
        f"Features: {result['Requested_Features']}",
    ]
    if HISTORICAL_IRRADIANCE:
        lines.append(
            "Historical irradiance methodology: train/validation use "
            f"'{HISTORICAL_IRRADIANCE_FEATURE}'; final test substitutes "
            f"'{FORECAST_IRRADIANCE}'."
        )
    lines.extend([
        "Best validation experiment (lowest RMSE):",
        "  Hyperparameters: " + json.dumps(result["Best_Hyperparameters"], sort_keys=True),
        f"  Epochs run: {result['Best_Epochs_Run']}",
        f"  Best validation loss: {result['Best_Validation_Loss']:.6f}",
        "  Validation errors:",
    ])
    for key, value in result["Validation_Metrics"].items():
        lines.append("    " + format_metric(key, value))
    lines.append("Final test errors:")
    for key, value in result["Test_Metrics"].items():
        lines.append("  " + format_metric(key, value))
    lines.extend([
        f"Average grid-search time per experiment: {result['Avg_Grid_Search_Time_Per_Experiment_Seconds']:.6f}s",
        f"Final train + test time: {result['Final_Train_Plus_Test_Time_Seconds']:.6f}s",
    ])
    return lines


def run_scenario(scenario_name, requested_features, train_df, val_df, test_df, device):
    features = scenario_training_features(requested_features)
    _c26_prep_t0 = time.perf_counter()  # [2026 temporal test]
    train_dataset = PVDataset(train_df, features, TARGET, is_train=True)
    val_dataset = PVDataset(
        val_df,
        features,
        TARGET,
        scaler_X=train_dataset.scaler_X,
        scaler_y=train_dataset.scaler_y,
        is_train=False,
    )
    test_dataset = PVDataset(
        make_test_dataframe(test_df),
        features,
        TARGET,
        scaler_X=train_dataset.scaler_X,
        scaler_y=train_dataset.scaler_y,
        is_train=False,
    )
    c26.RUN.note_data_prep(time.perf_counter() - _c26_prep_t0)  # [2026 temporal test]

    best_rmse = float("inf")
    best_config = None
    best_metrics = None
    best_epochs = None
    best_val_loss = None
    experiment_times = []

    _c26_grid_t0 = time.perf_counter()  # [2026 temporal test]
    for config in iter_grid_configs():
        set_all_seeds(42)
        train_loader, val_loader = make_loaders(train_dataset, val_dataset, config["Batch_Size"])
        model = build_model(len(features), config)
        start = time.perf_counter()
        model, epochs_run, validation_loss = train_quietly(
            model, train_loader, val_loader, 2000, config["LR"], device
        )
        validation_metrics, _, _ = predict_with_outputs(
            model, val_loader, train_dataset.scaler_y, device
        )
        experiment_times.append(time.perf_counter() - start)
        rmse = metric_value(validation_metrics, "RMSE")
        if rmse < best_rmse:
            best_rmse = rmse
            best_config = dict(config)
            best_metrics = dict(validation_metrics)
            best_epochs = int(epochs_run)
            best_val_loss = float(validation_loss)
        del model, train_loader, val_loader
        if device.type == "cuda":
            torch.cuda.empty_cache()
    c26.RUN.note_grid(time.perf_counter() - _c26_grid_t0, len(experiment_times))  # [2026 temporal test]

    if best_config is None:
        raise RuntimeError(f"No valid PatchTST configuration for {scenario_name}.")

    set_all_seeds(42)
    final_train_loader, final_val_loader = make_loaders(
        train_dataset, val_dataset, best_config["Batch_Size"]
    )
    final_test_loader = DataLoader(
        test_dataset, batch_size=best_config["Batch_Size"], shuffle=False
    )
    final_model = build_model(len(features), best_config)
    final_start = time.perf_counter()
    with c26.RUN.training_phase(device=device) as _c26_training:  # [2026 temporal test] TRAINING TIME (before any test)
        final_model, _, _ = train_quietly(
            final_model,
            final_train_loader,
            final_val_loader,
            2000,
            best_config["LR"],
            device,
        )
    _c26_t10 = time.perf_counter()  # [2026 temporal test]
    test_metrics, test_predictions, test_targets = predict_with_outputs(
        final_model, final_test_loader, train_dataset.scaler_y, device
    )
    _c26_test10_time = time.perf_counter() - _c26_t10  # [2026 temporal test]
    final_elapsed = time.perf_counter() - final_start
    # [2026 temporal test] external temporal test of the SAME selected final model
    _c26_m26 = _c26_p26 = _c26_t26 = _c26_time26 = None
    if c26.RUN.has_2026:
        _c26_p0 = time.perf_counter()
        _c26_ds26 = PVDataset(
            make_test_dataframe(c26.RUN.df_2026), features, TARGET,
            scaler_X=train_dataset.scaler_X, scaler_y=train_dataset.scaler_y, is_train=False,
        )
        _c26_loader26 = DataLoader(_c26_ds26, batch_size=best_config["Batch_Size"], shuffle=False)
        c26.RUN.note_data_prep(time.perf_counter() - _c26_p0)
        _c26_s26 = time.perf_counter()
        _c26_m26, _c26_p26, _c26_t26 = predict_with_outputs(final_model, _c26_loader26, train_dataset.scaler_y, device)
        _c26_time26 = time.perf_counter() - _c26_s26
    c26.RUN.store_final(
        model=final_model, scalers=(train_dataset.scaler_X, train_dataset.scaler_y), training=_c26_training,
        test10_time=_c26_test10_time, test2026_metrics=_c26_m26, test2026_pred=_c26_p26,
        test2026_true=_c26_t26, test2026_time=_c26_time26, final_training_data="train",
    )

    return {
        "Scenario": scenario_name,
        "Requested_Features": list(requested_features),
        "Training_Features": list(features),
        "Best_Hyperparameters": best_config,
        "Best_Epochs_Run": best_epochs,
        "Best_Validation_Loss": best_val_loss,
        "Validation_Metrics": best_metrics,
        "Test_Metrics": test_metrics,
        "Avg_Grid_Search_Time_Per_Experiment_Seconds": float(np.mean(experiment_times)),
        "Final_Train_Plus_Test_Time_Seconds": float(final_elapsed),
        "Test_Predictions": test_predictions.reshape(-1),
        "Test_Targets": test_targets.reshape(-1),
    }


def save_outputs(base_dir, scenario_results, prediction_table):
    script_stem = Path(__file__).stem
    csv_path = base_dir / f"{script_stem}.csv"
    txt_path = base_dir / f"{script_stem}.txt"

    summary_rows = []
    for result in scenario_results:
        row = {
            "record_type": "scenario_summary",
            "Model": "PatchTST",
            "Variant": MODEL_VARIANT,
            "Scenario": result["Scenario"],
            "Requested_Features": json.dumps(result["Requested_Features"]),
            "Training_Validation_Features": json.dumps(result["Training_Features"]),
            "Best_Hyperparameters": json.dumps(result["Best_Hyperparameters"], sort_keys=True),
            "Best_Epochs_Run": result["Best_Epochs_Run"],
            "Best_Validation_Loss": result["Best_Validation_Loss"],
            "Avg_Grid_Search_Time_Per_Experiment_Seconds": result["Avg_Grid_Search_Time_Per_Experiment_Seconds"],
            "Final_Train_Plus_Test_Time_Seconds": result["Final_Train_Plus_Test_Time_Seconds"],
        }
        for key, value in result["Best_Hyperparameters"].items():
            row[f"Hyperparameter_{key}"] = value
        for key, value in result["Validation_Metrics"].items():
            row[f"Validation_{key}"] = value
        for key, value in result["Test_Metrics"].items():
            row[f"Test_{key}"] = value
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    prediction_output = prediction_table.copy()
    prediction_output.insert(0, "record_type", "test_prediction")
    pd.concat([summary_df, prediction_output], ignore_index=True, sort=False).to_csv(
        csv_path, index=False
    )

    with open(txt_path, "w", encoding="utf-8") as txt_file:
        for result in scenario_results:
            txt_file.write("\n".join(scenario_report_lines(result)))
            txt_file.write("\n")
        txt_file.write("\n" + "=" * 70 + "\n")
        txt_file.write("TEST PREDICTIONS (same ordered dates for F0, F1, F2, F3)\n")
        txt_file.write("=" * 70 + "\n")
        prediction_table.to_csv(txt_file, index=False)

    return csv_path, txt_path


def main():
    base_dir = Path(__file__).resolve().parent
    input_path = resolve_input_path(base_dir)
    # [2026 temporal test] only data BEFORE 2026 enter the (unchanged) pipeline;
    # the 2026 days are kept apart in c26.RUN.df_2026 for the external test.
    df = c26.RUN.load_data(load_and_preprocess_data, str(input_path))

    required = {
        "date", "hour", TARGET,
        *{feature for scenario in FEATURE_SCENARIOS.values() for feature in scenario},
    }
    if HISTORICAL_IRRADIANCE:
        required.add(HISTORICAL_IRRADIANCE_FEATURE)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns after preprocessing: {missing}")

    train_df, val_df, test_df = split_data_by_month(df)
    c26.RUN.set_splits(train_df, val_df, test_df)  # [2026 temporal test]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scenario_results = []
    prediction_table = None

    for scenario_name, requested_features in FEATURE_SCENARIOS.items():
        c26.RUN.begin_scenario(scenario_name)  # [2026 temporal test]
        result = run_scenario(
            scenario_name, requested_features, train_df, val_df, test_df, device
        )
        scenario_results.append(result)
        c26.RUN.record(  # [2026 temporal test]
            result.get("Requested_Features", result.get("Features")),
            result.get("Training_Features", scenario_training_features(result.get("Requested_Features", result.get("Features")))),
            result["Best_Hyperparameters"], result["Validation_Metrics"], result["Test_Metrics"],
            avg_grid_time=result.get("Avg_Grid_Search_Time_Per_Experiment_Seconds"),
            test10_true=result.get("Test_Targets"), test10_pred=result.get("Test_Predictions"),
            test10_frame=result.get("Test_Time_Frame"),
            best_epochs_grid=result.get("Best_Epochs_Run"),
            best_val_loss_grid=result.get("Best_Validation_Loss"),
        )
        print("\n".join(scenario_report_lines(result)))

        current_identity = build_test_time_frame(
            test_df, expected_points=len(result["Test_Predictions"])
        )
        current_identity[TARGET] = result["Test_Targets"]
        if prediction_table is None:
            prediction_table = current_identity
        else:
            if not prediction_table[["datetime", "date", "hour"]].equals(
                current_identity[["datetime", "date", "hour"]]
            ):
                raise ValueError(f"Test timestamps for {scenario_name} differ from F0.")
            if not np.allclose(
                prediction_table[TARGET].to_numpy(dtype=float),
                current_identity[TARGET].to_numpy(dtype=float),
                equal_nan=True,
            ):
                raise ValueError(f"Actual test values for {scenario_name} differ from F0.")
        prediction_table[f"forecast_power_{scenario_name}"] = result["Test_Predictions"]

    pass  # [2026 temporal test] outputs are written by c26 (one CSV + one TXT, new names, new folder)


if __name__ == "__main__":
    # Total wall-clock time of this script; all modelling logic remains unchanged.
    import time as _total_time
    import os as _total_os
    from pathlib import Path
    import pandas as _total_pd

    _file_start = _total_time.perf_counter()
    c26.run_main(main, __file__)
    _file_elapsed = _total_time.perf_counter() - _file_start
    _file_csv = Path(__file__).with_suffix('.csv')
    if _file_csv.is_file():
        _file_df = _total_pd.read_csv(_file_csv)
        _file_df["Total_File_Execution_Time_s"] = _file_elapsed
        _file_tmp = _file_csv.with_name(_file_csv.name + ".timing.tmp")
        _file_df.to_csv(_file_tmp, index=False)
        _total_os.replace(_file_tmp, _file_csv)
    print(f"Total file execution time: {_file_elapsed:.2f} seconds", flush=True)
  # [2026 temporal test] runs the unchanged main()
