# Task 2 MATLAB implementation

This directory contains the manual and frozen GA-selected Mamdani controllers, the revised external input guard, official shifted CEC-2005 F6/F9 functions, and numeric reference inputs.

From MATLAB, change into this directory and run:

```matlab
addpath(pwd)
report = run_task2_matlab;
```

Base MATLAB is sufficient for the custom inference, parity checks and design plots. Fuzzy Logic Toolbox is optional; when available, the runner also checks native FIS objects. To inspect a native controller:

```matlab
[manual, parameters] = build_assistive_flc('manual');
fuzzyLogicDesigner(manual)
```

`evaluate_flc_exact.m` uses minimum conjunction/implication, maximum aggregation and a 201-point trapezoidal centroid. `centroid_trapz.m` preserves the original integration convention. The MATLAB built-in sample centroid uses different endpoint weights, so the custom defuzzifier is deliberate.

The included CSVs contain reference commands and rule strengths for 1,533 inputs per controller, plus CEC test cases. The supplied parameter JSON records the frozen selected design. `guarded_flc.m` gives valid manual overrides priority, clips finite out-of-domain sensor values and reports invalid/nonfinite inputs as faults.

The two official CEC shift vectors are from the [author-maintained CEC-2005 repository](https://github.com/P-N-Suganthan/CEC2005). `load_cec_shift.m` verifies their checksums. F6 uses `z=x-o+1`, bias 390; F9 uses `z=x-o`, bias -330. These are synthetic benchmark inputs, not personal data.

The runner writes timestamped output under `results/`; generated plots and archives remain ignored. It does not rerun genetic optimisation or change the frozen controller parameters. Publishing this repository did not execute MATLAB; the original coursework's MATLAB execution evidence is supplied separately with the submission.
