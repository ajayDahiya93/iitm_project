CS24M503 - M.Tech Phase I & II project - source package v3 (23 Nov 2026)

Layout
  code/      xrsim.py, features.py, defences.py        generator, features, defences
             run_experiments.py, run_final.py          experiments E1-E5 (+ E4b, guard)
             rerun_folds.py                            re-runs both scripts (resumable)
             diagrams.py, make_report_assets.py        figures, LaTeX tables, number macros
  results/   checkpoint.json (all results incl. per-fold accuracies), rerun.log
  report/    main.tex + chapter files, refs.bib, figs/, main.pdf

Rebuild
  cd code && python make_report_assets.py && python diagrams.py
  cd ../report && pdflatex main && bibtex main && pdflatex main && pdflatex main

v3 changes (problem statement and impact)
  * Sec 1.2 rewritten: "Why this leak matters to the user" (private display / public radio,
    content inference, undetectable and outside user control).
  * Ch 3 renamed "Threat Model, Privacy Harms, and Problem Statement"; new Table 3.1
    (realistic observers) and Sec 3.3 with Table 3.2 (levels L1-L6 of exposure, harm,
    evidence), why glasses are worse, consequences for wearer and vendor, impact on
    system performance; requirement R6 (no new signature).
  * Sec 2.3: related work on content inference (keystrokes, VoIP, video titles, smart home);
    MAC randomisation limits. 7 new references (incl. GDPR Art. 9 and DPDP Act 2023).
  * Phase III WP2: per-window typing / speech labels to measure level L2 directly.
  * Experiments re-run on 23 Nov: all 18 reported means and fold deviations identical to v2.
