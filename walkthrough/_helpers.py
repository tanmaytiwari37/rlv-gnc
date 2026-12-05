"""
Shared helpers for walkthrough scripts.

Provides: banner printing, PASS/FAIL/WARN reporting, matplotlib Agg backend setup,
path management, and common imports.
"""
from __future__ import annotations
import sys
import os
import subprocess
import platform
import time
from pathlib import Path
from typing import Any, Optional
import numpy as np

# Ensure matplotlib uses non-interactive backend (must be before pyplot import)
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CONFIGS = ROOT / "configs"
LOGS = ROOT / "logs"
WALKTHROUGH = ROOT / "walkthrough"

LOGS.mkdir(parents=True, exist_ok=True)

# Add src to path for imports
sys.path.insert(0, str(SRC))


def _sanitize_for_console(text: str) -> str:
    """Replace Unicode characters with ASCII equivalents for Windows console."""
    replacements = {
        '⊗': 'x',      # ⊗ (quaternion multiplication)
        'ω': 'omega',  # ω (omega)
        '→': '->',     # →
        '∞': 'inf',    # ∞
        '≤': '<=',     # ≤
        '≥': '>=',     # ≥
        '≈': '~=',     # ≈
        '−': '-',      # −
        '±': '+/-',    # ±
        '°': 'deg',    # °
        '√': 'sqrt',   # √
        '₀': '0',      # ₀
        '₁': '1',      # ₁
        '₂': '2',      # ₂
        '₃': '3',      # ₃
        '₄': '4',      # ₄
        '₅': '5',      # ₅
        '₆': '6',      # ₆
        '₇': '7',      # ₇
        '₈': '8',      # ₈
        '₉': '9',      # ₉
        '⁰': '0',      # ⁰
        'ⁱ': '1',      # ¹
        '⁲': '2',      # ²
        '⁳': '3',      # ³
        '⁴': '4',      # ⁴
        '⁵': '5',      # ⁵
        '⁶': '6',      # ⁶
        '⁷': '7',      # ⁷
        '⁸': '8',      # ⁸
        '⁹': '9',      # ⁹
        '⁻': '-',      # ⁻
        '⁺': '+',      # ⁺
        '⁾': '(',      # ⁽
        'ⁿ': ')',      # ⁾
        '⋅': '*',      # ⋅
        '⊙': 'circle', # ⊙
        '⊕': 'oplus',  # ⊕
        '⊗': 'otimes', # ⊗
        '⊓': 'square', # ⊓
        '⊔': 'sqcup',  # ⊔
        '⊂': 'subset', # ⊂
        '⊃': 'superset', # ⊃
        '⊆': 'subseteq', # ⊆
        '⊇': 'supseteq', # ⊇
        '∈': 'in',     # ∈
        '∉': 'notin',  # ∉
        '∀': 'forall', # ∀
        '∃': 'exists', # ∃
        '∄': 'notexists', # ∄
        '∅': 'emptyset', # ∅
        '∝': 'prop',   # ∝
        '∫': 'int',    # ∫
        '∂': 'partial', # ∂
        '∏': 'prod',   # ∏
        '∑': 'sum',    # ∑
        'Δ': 'Delta',  # Δ
        'δ': 'delta',  # δ
        'α': 'alpha',  # α
        'β': 'beta',   # β
        'γ': 'gamma',  # γ
        'θ': 'theta',  # θ
        'λ': 'lambda', # λ
        'μ': 'mu',     # μ
        'ρ': 'rho',    # ρ
        'σ': 'sigma',  # σ
        'τ': 'tau',    # τ
        'φ': 'phi',    # φ
        'χ': 'chi',    # χ
        'ψ': 'psi',    # ψ
        'ω': 'omega',  # ω
        'Ω': 'Omega',  # Ω
        '×': 'x',      # ×
        '÷': '/',      # ÷
    }
    for unicode_char, ascii_repl in replacements.items():
        text = text.replace(unicode_char, ascii_repl)
    return text


def print_banner(step_num: int, title: str, what: str, why: str, equation: str) -> None:
    """Print a formatted step banner (Unicode-safe for Windows console)."""
    line = "=" * 72
    print(f"\n{line}")
    print(f"STEP {step_num:02d}: {_sanitize_for_console(title)}")
    print(f"  What we are checking: {_sanitize_for_console(what)}")
    print(f"  Why it matters for landing a rocket: {_sanitize_for_console(why)}")
    print(f"  Key equation: {_sanitize_for_console(equation)}")
    print(f"{line}\n")


def print_result(name: str, computed: Any, expected: Any, tol: float = 1e-6,
                 unit: str = "") -> tuple[bool, str]:
    """
    Compare computed vs expected, print result, return (passed, status_str).
    """
    safe_name = _sanitize_for_console(name)
    safe_unit = _sanitize_for_console(unit)
    if isinstance(computed, (np.ndarray, list)) and isinstance(expected, (np.ndarray, list)):
        computed = np.asarray(computed)
        expected = np.asarray(expected)
        if computed.shape != expected.shape:
            msg = f"SHAPE MISMATCH: {computed.shape} vs {expected.shape}"
            return False, f"FAIL  {safe_name}: {msg}"
        diff = np.abs(computed - expected)
        max_diff = np.max(diff)
        rel_diff = max_diff / (np.abs(expected) + 1e-12)
        max_rel = np.max(rel_diff)
        passed = max_rel < tol or max_diff < tol
        status = "PASS" if passed else "FAIL"
        print(f"  {status}  {safe_name}: max|diff|={max_diff:.3e}, max|rel|={max_rel:.3e} {safe_unit}")
        return passed, status
    else:
        # Scalar comparison
        try:
            diff = abs(float(computed) - float(expected))
            rel = diff / (abs(float(expected)) + 1e-12)
            passed = rel < tol or diff < tol
            status = "PASS" if passed else "FAIL"
            print(f"  {status}  {safe_name}: computed={computed:.6g}, expected={expected:.6g} {safe_unit} (diff={diff:.3e})")
            return passed, status
        except Exception:
            # Non-numeric comparison
            passed = computed == expected
            status = "PASS" if passed else "FAIL"
            print(f"  {status}  {safe_name}: computed={computed}, expected={expected}")
            return passed, status


def print_warn(name: str, msg: str) -> None:
    """Print a warning."""
    print(f"  WARN  {_sanitize_for_console(name)}: {_sanitize_for_console(msg)}")


def print_fail_causes(causes: list[str]) -> None:
    """Print likely failure causes."""
    print("  Most likely causes:")
    for i, c in enumerate(causes, 1):
        print(f"    {i}. {_sanitize_for_console(c)}")


def save_plot(fig: plt.Figure, filename: str) -> Path:
    """Save figure to logs/ as PNG and close."""
    path = LOGS / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {path}")
    return path


def get_git_info() -> dict[str, str]:
    """Get git commit hash and branch."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                         cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        return {"commit": commit, "branch": branch}
    except Exception:
        return {"commit": "unknown", "branch": "unknown"}


def print_env_info() -> None:
    """Print Python, key packages, and environment info."""
    import numba
    import cvxpy
    import clarabel
    import scipy

    print(f"  Python: {sys.version.split()[0]}")
    print(f"  Platform: {platform.platform()}")
    print(f"  NumPy: {np.__version__}")
    print(f"  Numba: {numba.__version__}")
    print(f"  SciPy: {scipy.__version__}")
    print(f"  CVXPY: {cvxpy.__version__}")
    print(f"  Clarabel: {clarabel.__version__}")

    # Env vars
    for var in ["UV_PROJECT_ENVIRONMENT", "NUMBA_CACHE_DIR", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
        val = os.environ.get(var, "NOT SET")
        print(f"  {var}: {val}")

    git = get_git_info()
    print(f"  Git: {git['branch']} @ {git['commit']}")


def time_numba_jit(func, *args, n_warmup: int = 3, n_timed: int = 100) -> float:
    """Time a numba-compiled function after warmup."""
    # Warmup
    for _ in range(n_warmup):
        func(*args)
    # Timed
    t0 = time.perf_counter()
    for _ in range(n_timed):
        func(*args)
    t1 = time.perf_counter()
    return (t1 - t0) / n_timed * 1e6  # microseconds per call


def quat_to_dcm_simple(q: np.ndarray) -> np.ndarray:
    """Reference quaternion to DCM (body->inertial, scalar-first, Hamilton)."""
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
    ])


def quat_mul_simple(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 (scalar-first)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])


def quat_exp_simple(v: np.ndarray) -> np.ndarray:
    """Exponential map: so(3) vector -> unit quaternion (scalar-first)."""
    theta = np.linalg.norm(v)
    if theta < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = v / theta
    half = 0.5 * theta
    return np.array([np.cos(half), *(axis * np.sin(half))])


def load_yaml_config(path: Path | str | None = None) -> dict:
    """Load YAML config as dict."""
    import yaml
    if path is None:
        path = CONFIGS / "vehicle.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


# Common physical constants
G0 = 9.80665  # m/s^2


if __name__ == "__main__":
    print_env_info()