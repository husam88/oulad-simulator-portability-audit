"""Run the full analysis in order. Usage: python run_all.py [--from N]"""
import subprocess, sys
from pathlib import Path

STEPS = [
    ["d01_build_states.py"], ["h01_course_state.py"], ["p02_cross_presentation.py", "run"],
    ["p01b_power_bootstrap.py"],
    ["k01_portability.py"], ["k01b_what_is_it.py"], ["k01c_gradient_placebo.py"], ["k01d_signal_check.py"],
    ["k01e_within_cell_noise.py"], ["k01f_bounds_placebos.py"], ["k04_final_checks.py"],
    ["k05_shift_stability.py"], ["k06_rival_forms.py"], ["k07_interval_and_equal_info.py"],
    ["k09_prediction_value.py"], ["h02_course_policy.py", "tables"], ["h02_course_policy.py", "report"],
    ["h02_course_policy.py", "q"], ["k02_policy.py"], ["k10_regret_null.py"],
    ["k11_shift_last_year.py"], ["k12_forecast_checks.py"],
]
CODE = Path(__file__).resolve().parent / "code"
LOGS = Path(__file__).resolve().parent / "results" / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
start = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else 1
for i, step in enumerate(STEPS, 1):
    if i < start:
        continue
    log = LOGS / f"{i:02d}_{'_'.join(s.replace('.py', '') for s in step)}.txt"
    print(f"[{i}/{len(STEPS)}] {' '.join(step)}", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, *step], cwd=CODE, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        sys.exit(f"step {i} failed; see {log}")
print("done")
