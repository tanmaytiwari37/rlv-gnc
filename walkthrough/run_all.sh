#!/usr/bin/env bash
# ==============================================================================
# WALKTHROUGH RUNNER - Executes all verification steps in order
# ==============================================================================
# Usage: bash walkthrough/run_all.sh
# Runs each step with uv, saves output to logs/step_XX.txt, prints summary
# ==============================================================================

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Paths
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WALKTHROUGH_DIR="$ROOT/walkthrough"
LOGS_DIR="$ROOT/logs"

mkdir -p "$LOGS_DIR"

# Steps to run (in order)
STEPS=(
    "step_00_environment.py"
    "step_01_conventions.py"
    "step_02_vehicle_sanity.py"
    "step_03_free_fall.py"
    "step_04_hover.py"
    "step_05_mass_and_rocket_eq.py"
    "step_06_conservation.py"
    "step_07_jacobians.py"
    "step_08_lcvx_3dof.py"
    "step_09_scvx_6dof.py"
    "step_10_controller_on_lcvx.py"
    "step_11_mekf.py"
    "step_12_closed_loop_nominal.py"
    "step_13_monte_carlo_smoke.py"
)

# Results tracking
declare -A STEP_STATUS
declare -A STEP_REASON

echo -e "${BLUE}==============================================================================${NC}"
echo -e "${BLUE}  GNC SIMULATOR WALKTHROUGH - Running all verification steps${NC}"
echo -e "${BLUE}==============================================================================${NC}"
echo ""

# Run each step
for step_file in "${STEPS[@]}"; do
    step_num="${step_file#step_}"
    step_num="${step_num%%_*}"
    step_name="${step_file%.py}"

    log_file="$LOGS_DIR/${step_name}.txt"

    echo -e "${BLUE}>>> Running ${step_name}...${NC}"

    # Run with uv, tee to log file and stdout (UTF-8 for Unicode in equations)
    cd "$ROOT"
    if PYTHONIOENCODING=utf-8 uv run python "walkthrough/${step_file}" 2>&1 | tee "$log_file"; then
        # Check the last line for OVERALL status
        if grep -q "OVERALL: PASS" "$log_file"; then
            STEP_STATUS["$step_name"]="PASS"
            # Extract reason from log
            reason=$(grep "OVERALL: PASS" "$log_file" | sed 's/.*OVERALL: PASS - //')
            STEP_REASON["$step_name"]="$reason"
            echo -e "${GREEN}    ✓ PASS${NC}"
        elif grep -q "OVERALL: FAIL" "$log_file"; then
            STEP_STATUS["$step_name"]="FAIL"
            reason=$(grep "OVERALL: FAIL" "$log_file" | sed 's/.*OVERALL: FAIL - //')
            STEP_REASON["$step_name"]="$reason"
            echo -e "${RED}    ✗ FAIL${NC}"
        elif grep -q "OVERALL: WARN" "$log_file"; then
            STEP_STATUS["$step_name"]="WARN"
            reason=$(grep "OVERALL: WARN" "$log_file" | sed 's/.*OVERALL: WARN - //')
            STEP_REASON["$step_name"]="$reason"
            echo -e "${YELLOW}    ⚠ WARN${NC}"
        else
            STEP_STATUS["$step_name"]="UNKNOWN"
            STEP_REASON["$step_name"]="No OVERALL line found"
            echo -e "${YELLOW}    ? UNKNOWN${NC}"
        fi
    else
        STEP_STATUS["$step_name"]="ERROR"
        STEP_REASON["$step_name"]="Script crashed (non-zero exit)"
        echo -e "${RED}    ✗ ERROR (crashed)${NC}"
    fi

    echo ""
done

# Print summary table
echo -e "${BLUE}==============================================================================${NC}"
echo -e "${BLUE}  SUMMARY${NC}"
echo -e "${BLUE}==============================================================================${NC}"
printf "%-4s | %-35s | %-6s | %s\n" "Step" "Title" "Status" "Reason"
echo "------|------------------------------------|--------|----------------------------------------"

for i in "${!STEPS[@]}"; do
    step_file="${STEPS[$i]}"
    step_name="${step_file%.py}"
    step_num=$(printf "%02d" $((i+1)))
    title="${step_name#step_${step_num}_}"
    title="${title//_/ }"
    status="${STEP_STATUS[$step_name]:-UNKNOWN}"
    reason="${STEP_REASON[$step_name]:-}"

    case "$status" in
        PASS) status_color="${GREEN}${status}${NC}" ;;
        FAIL) status_color="${RED}${status}${NC}" ;;
        WARN) status_color="${YELLOW}${status}${NC}" ;;
        *) status_color="${status}" ;;
    esac

    printf "%-4s | %-35s | %-6s | %s\n" "$step_num" "$title" "$status" "$reason"
done

echo ""

# Save summary to file
SUMMARY_FILE="$LOGS_DIR/SUMMARY.txt"
{
    echo "GNC Walkthrough Summary"
    echo "======================="
    echo "Date: $(date)"
    echo "Git: $(cd "$ROOT" && git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
    echo ""
    printf "%-4s | %-35s | %-6s | %s\n" "Step" "Title" "Status" "Reason"
    echo "------|------------------------------------|--------|----------------------------------------"
    for i in "${!STEPS[@]}"; do
        step_file="${STEPS[$i]}"
        step_name="${step_file%.py}"
        step_num=$(printf "%02d" $((i+1)))
        title="${step_name#step_${step_num}_}"
        title="${title//_/ }"
        status="${STEP_STATUS[$step_name]:-UNKNOWN}"
        reason="${STEP_REASON[$step_name]:-}"
        printf "%-4s | %-35s | %-6s | %s\n" "$step_num" "$title" "$status" "$reason"
    done
} > "$SUMMARY_FILE"

echo -e "${BLUE}Summary saved to: ${SUMMARY_FILE}${NC}"

# Exit code based on any FAIL/ERROR
for status in "${STEP_STATUS[@]}"; do
    if [[ "$status" == "FAIL" || "$status" == "ERROR" ]]; then
        echo -e "${RED}Some steps failed. Check logs/ for details.${NC}"
        exit 1
    fi
done

echo -e "${GREEN}All steps passed!${NC}"
exit 0