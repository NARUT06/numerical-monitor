# Member E — Finite differences and rate of change (CSC4104)

Files
- `finite_differences.py` — forward/backward/central/second-derivative functions, data versions, h-effect table
- `test_finite_differences.py` — pytest (valid, boundary, invalid, hand-solution/convergence cases)
- `run_demo.py` — builds `h_effect_table.csv` and `h_error_plot.png`, or analyses the team's csv
- `E_report_page.docx` — report page (fill the yellow fields with the team's data results)

Run
    pip install numpy matplotlib pytest
    pytest -v
    python run_demo.py
    python run_demo.py --csv data.csv --x <xcol> --y <ycol> --xunit s --yunit "C"

Rules respected: methods hand-programmed, NumPy for vector ops only, h <= 0 rejected,
non-uniform data rejected. AI assistance (Claude) disclosed in the report page.
