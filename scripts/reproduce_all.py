#!/usr/bin/env python
"""
Reproduce all verification steps.

Runs the test suite, step_10 nominal, step_11 MEKF, step_13 failures,
demo seed 0 (--no-open) and prints one PASS/FAIL summary table.
Monte Carlo only with `--mc` (passes --num-runs 100).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def run_cmd(cmd: list[str], description: str, timeout: int = 300) -> tuple[bool, str]:
    """Run a command and return (success, output)."""
    # Set MPLBACKEND=Agg in environment
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    # On Windows, use shell=True for commands like "uv run"
    use_shell = sys.platform == "win32"
    cmd_str = " ".join(cmd)

    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {cmd_str}")
    print(f"{'='*60}")
    try:
        result = subprocess.run(cmd_str, capture_output=True, text=True, timeout=timeout, env=env, shell=use_shell)
        success = result.returncode == 0
        output = result.stdout + result.stderr
        if success:
            print(f"✅ PASS: {description}")
        else:
            print(f"❌ FAIL: {description}")
            print(output[-2000:] if len(output) > 2000 else output)
        return success, output
    except subprocess.TimeoutExpired:
        print(f"❌ TIMEOUT: {description}")
        return False, "TIMEOUT"
    except Exception as e:
        print(f"❌ ERROR: {description} - {e}")
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description="Reproduce all verification steps")
    parser.add_argument("--mc", action="store_true", help="Also run Monte Carlo (100 runs)")
    args = parser.parse_args()

    results = []

    # 1. Test suite
    success, output = run_cmd(
        ["uv", "run", "pytest", "-q"],
        "Full test suite",
        timeout=300
    )
    results.append(("Test suite", success))

    # 2. Step 10: Nominal landing (truth navigation)
    success, output = run_cmd(
        ["uv", "run", "python", "walkthrough/step_10_controller_on_lcvx.py"],
        "Step 10: Nominal landing",
        timeout=120
    )
    results.append(("Step 10 nominal", success))

    # 3. Step 11: MEKF offline consistency (NEES)
    success, output = run_cmd(
        ["uv", "run", "python", "walkthrough/step_11_mekf.py"],
        "Step 11: MEKF NEES",
        timeout=120
    )
    results.append(("Step 11 MEKF NEES", success))

    # 4. Step 13: Failure cases
    success, output = run_cmd(
        ["uv", "run", "python", "walkthrough/step_13_failures.py"],
        "Step 13: Failure cases",
        timeout=120
    )
    results.append(("Step 13 failures", success))

    # 5. Demo seed 0 (--no-open)
    success, output = run_cmd(
        ["uv", "run", "python", "scripts/demo.py", "--seed", "0", "--no-open"],
        "Demo seed 0",
        timeout=120
    )
    results.append(("Demo seed 0", success))

    # 6. Monte Carlo (optional)
    if args.mc:
        success, output = run_cmd(
            ["uv", "run", "python", "scripts/run_mc.py", "--num-runs", "100"],
            "Monte Carlo 100 runs",
            timeout=600
        )
        results.append(("Monte Carlo 100", success))

    # Print summary table
    print("\n" + "=" * 60)
    print("REPRODUCE_ALL SUMMARY")
    print("=" * 60)
    print(f"{'Step':<25} {'Result':<10}")
    print("-" * 60)
    all_pass = True
    for name, success in results:
        status = "PASS" if success else "FAIL"
        if not success:
            all_pass = False
        print(f"{name:<25} {status:<10}")
    print("-" * 60)
    print(f"{'OVERALL':<25} {'PASS' if all_pass else 'FAIL':<10}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())