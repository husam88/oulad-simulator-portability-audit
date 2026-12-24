# Student-State Portability Audit for RL Advising Simulators

Code for the paper:

> H. N. Yasin, "Does Student State Predict Success Consistently Across Courses? A Portability Audit for Reinforcement Learning Simulators in Academic Advising," manuscript, 2026.

The code applies a portability audit to count-based reinforcement learning (RL) simulators built on the Open University Learning Analytics Dataset (OULAD). The audit has four checks (Procedure 1 in the paper):

1. **Forecast check:** compare simulator forecasts of course outcomes with last year's course rates and with an information-matched lookup.
2. **Measurement check:** compare the assessment counts, weights and timing behind each state level across courses.
3. **Split check:** separate a course-level shift from a state-by-course interaction against a simulated noise floor, and test whether the interaction repeats on new students.
4. **Policy-cost check:** in known-truth MDPs with assumed effects, report the policy cost of ignoring course as a share of the assumed gain.

Section and table numbers below follow the manuscript. Comments inside the scripts use Roman numerals for the same items: Section IV-C is Section 4.3, and Table II is Table 2.

## Data

OULAD is public under a CC BY 4.0 licence and is not redistributed here. Download it from <https://analyse.kmi.open.ac.uk/open_dataset> and put the seven csv files in `data/OULAD/`:

```
assessments.csv  courses.csv  studentAssessment.csv  studentInfo.csv
studentRegistration.csv  studentVle.csv  vle.csv
```

Or set the environment variable `OULAD_DIR` to the folder that holds them.

Dataset reference: J. Kuzilek, M. Hlosta, and Z. Zdrahal, "Open University Learning Analytics dataset," *Scientific Data*, vol. 4, 170171, 2017.

## Installation

Python 3.11 or later.

```
pip install -r requirements.txt
```

## Running

Run every step in order with:

```
python run_all.py
```

Or run single scripts from the `code/` folder. Outputs go to `results/` (csv and txt) and `work/` (panels and caches, regenerated as needed). All random draws use fixed seeds (2026), and results do not depend on the number of parallel workers. Several scripts use up to 14 parallel workers through joblib; the policy scripts (`h02`, `k02`) are the slowest and can take hours on a laptop.

| Step | Script | Produces |
|---|---|---|
| 1 | `d01_build_states.py` | Enrollment-step panel at 28-day steps (Section 3) |
| 2 | `h01_course_state.py` | Course forecasts of the simulators and last year's rate |
| 3 | `p02_cross_presentation.py run` | The specified test, 2014J against 2014B (Section 4.3) |
| 4 | `p01b_power_bootstrap.py` | False-positive rate and power of the specified test (Section 4.3) |
| 5 | `k01_portability.py` | Shift and interaction sizes, repeat, assessment design, forecast table |
| 6 | `k01b_what_is_it.py` | Where the repeating pattern sits |
| 7 | `k01c_gradient_placebo.py` | Course gradients against placebos; Holm adjustment |
| 8 | `k01d_signal_check.py` | Signal and shared variance; intake and finer measures |
| 9 | `k01e_within_cell_noise.py` | Noise floor corrected for within-cell heterogeneity |
| 10 | `k01f_bounds_placebos.py` | Covariance ceiling; fall in shared variance with placebos |
| 11 | `k04_final_checks.py` | Length-aware simulator; ten other state definitions; leave-one-module-out |
| 12 | `k05_shift_stability.py` | Stability of the course shift |
| 13 | `k06_rival_forms.py` | Rival forms of the interaction |
| 14 | `k07_interval_and_equal_info.py` | Bootstrap intervals for the split; information-matched lookup |
| 15 | `k09_prediction_value.py` | Individual prediction (log loss) |
| 16 | `h02_course_policy.py tables`, `report`, `q` | Known-truth policy experiments |
| 17 | `k02_policy.py` | Policy factorial over effect variation (tau) and other effect forms |
| 18 | `k10_regret_null.py` | Pooled policy regret against a sampling null (Table S12) |
| 19 | `k11_shift_last_year.py` | Last year's course rates against the fitted shift |
| 20 | `k12_forecast_checks.py` | Per-course forecast checks, including 2014B fitted on 2013B only |

`d02_rq123.py`, `d06_rl.py`, `d09_rl_extend.py` and `d10_transfer_exact.py` are shared modules (data loading, state tiers, simulators, known-truth worlds and policy search); `paths.py` sets the folder locations.

## Where each result comes from

| Paper item | Script(s) |
|---|---|
| Table 2 | `k01_portability.py` |
| Table 3 | `p02_cross_presentation.py`, `k01c_gradient_placebo.py`, `k01d_signal_check.py` |
| Section 4.3, false-positive rate and power | `p01b_power_bootstrap.py` |
| Table 4 | `k01f_bounds_placebos.py` |
| Table 5 and Section 5.3 | `h01_course_state.py`, `k01_portability.py`, `k04_final_checks.py`, `k07_interval_and_equal_info.py`, `k11_shift_last_year.py`, `k12_forecast_checks.py` |
| Tables S1, S8 | `k04_final_checks.py` |
| Table S2 | `k06_rival_forms.py` |
| Table S3 | `k01c_gradient_placebo.py` |
| Table S4 | `k01f_bounds_placebos.py` |
| Table S5 | `k07_interval_and_equal_info.py` (`UNIT=module` for module resampling) |
| Tables S6, S7 (and the data behind Figure 5) | `k02_policy.py` |
| Tables S9, S10 | `k01_portability.py` |
| Table S11 | `k09_prediction_value.py` |
| Table S12 | `k10_regret_null.py` |

## Licence

Code: MIT (see `LICENSE`). Data: OULAD, CC BY 4.0, by its authors.
