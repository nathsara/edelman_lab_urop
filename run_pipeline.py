"""
run_pipeline.py

Single entry point to reproduce all results from raw data.
Run from the repo root:

    python run_pipeline.py

All figures are saved to figures/{stage_name}/ by default.
To override the figures destination:

    python run_pipeline.py --figures_dir /some/other/path

Note: significance testing (P3/P6, washout vs baseline) is handled separately
in shared/significance_testing.py and is not part of this pipeline. Pipeline
design reflects the decisions informed by those tests.
"""

import argparse
import sys
from pathlib import Path

from shared.raw_data_processing import process_all_animals
from shared.catheter_phase_config import ANIMAL_PHASES
from shared.catheter_data_init import (
    find_vbu_lvv_folder, create_data_df, create_raw_phase_data,
    create_aop_data_df, create_aop_phase_data,
    create_coarse_phase_data, create_coarse_aop_phase_data, COARSE_DRUGS,
)
from shared.catheter_data_processing import combined_phase_data
from shared.significance_testing import run_p3_p6_test, run_washout_test, Tee
from shared.drug_dose_normalization import normalize_all_dose_columns
from shared.percent_change_processing import generate_all_percent_change_files
from ct_drug_effect_analysis.process import process_coarse_phase
import pandas as pd
import importlib.util
import os

# Non-interactive backend -- figures are saved directly (savefig), never
# displayed, when generated from the pipeline. Must be set before any
# matplotlib.pyplot import happens, including inside the fig_code scripts
# imported below via importlib.
import matplotlib
matplotlib.use("Agg")

# Catheter-derived pipeline scope: normal cohort ONLY. Baseline cohort is out
# of scope for catheter-derived metrics -- see PROJECT_DECISIONS.md.
CATHETER_ANIMAL_IDS = ["202", "203", "205", "221"]


def _generate_catheter_raw_data(repo_root, force=False):
    """
    Stage 0b: for each normal-cohort animal, load raw VBU ECG/LVP data and
    slice it into per-phase pickles (catheter_data_init.create_data_df +
    create_raw_phase_data), then do the same for AOP
    (create_aop_data_df + create_aop_phase_data), using the SAME per-phase
    timestamps as ECG/LVP so all three signals land at identical
    per-phase granularity.

    Skips animals whose expected output already exists on disk, unless
    force=True -- this step is expensive (~2.5 min + ~15 min across all 4
    animals for ECG/LVP, plus a further AOP pass) and its output doesn't
    change between runs unless the raw data itself changes, so re-running it
    every single pipeline invocation isn't worth the cost by default.

    HALTS on any error -- no per-animal try/except/continue. A partial or
    missing set of per-phase pickles must never be silently left in place.
    """
    repo_root = Path(repo_root)
    raw_root = repo_root / "data" / "raw"
    raw_phase_root = repo_root / "data" / "processed" / "catheter_derived" / "raw_phase_data"

    for animal_id in CATHETER_ANIMAL_IDS:
        animal_dir = raw_phase_root / animal_id
        raw_hd_pickle = animal_dir / f"raw_hd_data_{animal_id}.pkl"

        matches = list(raw_root.glob(f"VBU_{animal_id}_*"))
        if not matches:
            raise FileNotFoundError(f"No VBU folder found for animal {animal_id} under {raw_root}")
        vbu_folder = matches[0]

        if raw_hd_pickle.exists() and not force:
            print(f"[SKIP] {animal_id} raw combined ECG/LVP data already exists at {raw_hd_pickle}")
        else:
            lvv_folder = find_vbu_lvv_folder(vbu_folder, animal_id)
            create_data_df(lvv_folder, animal_id, output_dir=animal_dir)
            print(f"[OK]   {animal_id} raw combined ECG/LVP data -> {raw_hd_pickle}")

        expected_phase_files = []
        for label in ANIMAL_PHASES[animal_id]:
            expected_phase_files.append(animal_dir / f"{label}_ecg_raw.pkl")
            expected_phase_files.append(animal_dir / f"{label}_lvp_raw.pkl")

        if all(f.exists() for f in expected_phase_files) and not force:
            print(f"[SKIP] {animal_id} per-phase raw data already exists ({len(expected_phase_files) // 2} phases)")
            continue

        csv_path = vbu_folder / f"{animal_id}_TDvAIC.csv"
        if not csv_path.exists():
            alt_path = vbu_folder / f"{animal_id}_AICvTD.csv"
            if alt_path.exists():
                csv_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Could not find {animal_id}_TDvAIC.csv (or _AICvTD.csv) in {vbu_folder}"
                )

        create_raw_phase_data(
            animal_summary_csv=csv_path,
            raw_hd_data_pickle=raw_hd_pickle,
            animal_id=animal_id,
            output_dir=animal_dir,
        )
        print(f"[OK]   {animal_id} per-phase raw data ({len(ANIMAL_PHASES[animal_id])} phases) -> {animal_dir}")

    for animal_id in CATHETER_ANIMAL_IDS:
        # Separate loop from the ECG/LVP one above (rather than folding in) --
        # keeps this additive: AOP extraction never touches or re-runs the
        # already-confirmed-working ECG/LVP step, even if AOP fails or needs
        # re-running later.
        animal_dir = raw_phase_root / animal_id
        raw_aop_pickle = animal_dir / f"raw_aop_data_{animal_id}.pkl"

        matches = list(raw_root.glob(f"VBU_{animal_id}_*"))
        if not matches:
            raise FileNotFoundError(f"No VBU folder found for animal {animal_id} under {raw_root}")
        vbu_folder = matches[0]

        if raw_aop_pickle.exists() and not force:
            print(f"[SKIP] {animal_id} raw combined AOP data already exists at {raw_aop_pickle}")
        else:
            lvv_folder = find_vbu_lvv_folder(vbu_folder, animal_id)
            create_aop_data_df(lvv_folder, animal_id, output_dir=animal_dir)
            print(f"[OK]   {animal_id} raw combined AOP data -> {raw_aop_pickle}")

        expected_aop_files = [animal_dir / f"{label}_aop_raw.pkl" for label in ANIMAL_PHASES[animal_id]]
        if all(f.exists() for f in expected_aop_files) and not force:
            print(f"[SKIP] {animal_id} per-phase AOP data already exists ({len(expected_aop_files)} phases)")
            continue

        csv_path = vbu_folder / f"{animal_id}_TDvAIC.csv"
        if not csv_path.exists():
            alt_path = vbu_folder / f"{animal_id}_AICvTD.csv"
            if alt_path.exists():
                csv_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Could not find {animal_id}_TDvAIC.csv (or _AICvTD.csv) in {vbu_folder}"
                )

        create_aop_phase_data(
            animal_summary_csv=csv_path,
            raw_aop_data_pickle=raw_aop_pickle,
            animal_id=animal_id,
            output_dir=animal_dir,
        )
        print(f"[OK]   {animal_id} per-phase AOP data ({len(ANIMAL_PHASES[animal_id])} phases) -> {animal_dir}")


def _generate_catheter_summaries(repo_root, force=False):
    """
    Stage 0c: run the dp/dt max/min + LVEDP + PP/MAP/HR-catheter
    signal-processing pipeline for each normal-cohort animal, producing
    {animal_id}_catheter_summary.pkl (mean/std per phase) AND, alongside it,
    the full per-beat data for all six metrics under
    data/processed/catheter_derived/per_beat_data/{animal_id}/ (one pickle
    per phase per metric -- the final, fully-processed series each summary
    mean/std is computed from, not intermediate half-baked versions).

    Skips animals whose summary pickle already exists, unless force=True.

    HALTS on any error (combined_phase_data itself halts per-phase, and no
    try/except wraps the per-animal loop here either) -- a partial or
    missing summary pickle must never be silently left in place.
    """
    repo_root = Path(repo_root)
    raw_phase_root = repo_root / "data" / "processed" / "catheter_derived" / "raw_phase_data"
    summary_dir = repo_root / "data" / "processed" / "catheter_derived" / "summary_data"

    for animal_id in CATHETER_ANIMAL_IDS:
        summary_path = summary_dir / f"{animal_id}_catheter_summary.pkl"
        if summary_path.exists() and not force:
            print(f"[SKIP] {animal_id} catheter summary already exists at {summary_path}")
            continue

        combined_phase_data(
            animal_id=animal_id,
            raw_phase_dir=raw_phase_root / animal_id,
            output_dir=summary_dir,
            plot=False,
            per_beat_dir=repo_root / "data" / "processed" / "catheter_derived" / "per_beat_data" / animal_id,
        )


IMPELLA_SIGNIFICANCE_METRICS = ["AIC", "TD", "PP_impella", "HR_impella", "SmartPump", "MAP_impella"]


def _run_impella_significance_testing(repo_root):
    """
    Stage 0a2: runs both significance tests (P3 vs P6, washout vs baseline)
    against the Impella-derived summary data, for all six Impella-derived
    metrics -- the mirror of _run_catheter_significance_testing() below, for
    the other dataset. Same shared/significance_testing.py, no code changes
    needed there either; same Tee-redirection replication.

    Always runs fresh (no skip-if-exists), same rationale as the catheter
    version -- fast, pure statistics, and naturally overwrites prior results.

    Output: data/processed/impella_derived/summary_data/significance_results.txt
    """
    repo_root = Path(repo_root)
    processed_dir = repo_root / "data" / "processed" / "impella_derived" / "summary_data"
    output_path = processed_dir / "significance_results.txt"

    tee = Tee(output_path)
    real_stdout = sys.stdout
    sys.stdout = tee
    try:
        run_p3_p6_test(processed_dir, IMPELLA_SIGNIFICANCE_METRICS, "phase_summary")
        run_washout_test(processed_dir, IMPELLA_SIGNIFICANCE_METRICS, "phase_summary")
    finally:
        sys.stdout = real_stdout
        tee.close()
    print(f"Impella-derived significance testing results saved to: {output_path}")


CATHETER_SIGNIFICANCE_METRICS = ["dpdt_max", "dpdt_min", "lvedp", "PP_catheter", "MAP_catheter", "HR_catheter"]


def _run_catheter_significance_testing(repo_root):
    """
    Stage 0c2: runs both significance tests (P3 vs P6, washout vs baseline)
    against the catheter-derived summary data, for all six catheter-derived
    metrics. shared/significance_testing.py needed NO code changes for this
    -- it was already built fully generic over metric names/dataset location
    (see its module docstring); only the CLI's __main__ block (argument
    parsing + Tee output redirection) wasn't factored into an importable
    function, so that's replicated here directly.

    Always runs fresh (no skip-if-exists) -- this is fast (pure statistics
    over already-computed summary data, no signal processing), and Tee opens
    its output file in write mode, so this naturally overwrites whatever
    results were there before (e.g. an earlier partial run covering only
    dpdt_max/dpdt_min/lvedp, from before PP/HR/MAP-catheter existed) with
    the full six-metric result -- exactly the desired "more comprehensive,
    replaces previous" behavior, with no special-case code needed for it.

    Output: data/processed/catheter_derived/summary_data/significance_results.txt
    """
    repo_root = Path(repo_root)
    processed_dir = repo_root / "data" / "processed" / "catheter_derived" / "summary_data"
    output_path = processed_dir / "significance_results.txt"

    tee = Tee(output_path)
    real_stdout = sys.stdout
    sys.stdout = tee
    try:
        run_p3_p6_test(processed_dir, CATHETER_SIGNIFICANCE_METRICS, "catheter_summary")
        run_washout_test(processed_dir, CATHETER_SIGNIFICANCE_METRICS, "catheter_summary")
    finally:
        sys.stdout = real_stdout
        tee.close()
    print(f"Catheter-derived significance testing results saved to: {output_path}")


FIG_CODE_DIR = Path(__file__).resolve().parent / "fig_code"


def _load_fig_code_module(filename):
    """
    Loads a fig_code/*.py script as a module via importlib -- each one is a
    genuine standalone file (has its own `if __name__ == "__main__":` block
    for manual testing), so it's loaded by file path rather than a normal
    package import. This does not change that, just also allows the
    pipeline to call the same functions directly.
    """
    path = FIG_CODE_DIR / filename
    spec = importlib.util.spec_from_file_location(filename[:-3].replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _generate_all_figures(repo_root):
    """
    Stage 0g: generates every final figure via the fig_code/*.py scripts --
    replaces the old legacy-plots.py-based placeholder step entirely. Each
    script saves its own output (save=True) rather than displaying --
    nothing here blocks waiting for a window to be closed.

    HALTS on any error -- consistent with the rest of this pipeline.
    """
    print("  -> Baseline cohort analysis...")
    m = _load_fig_code_module("baseline_plots.py")
    m.make_baseline_analysis_figure(save=True)

    print("  -> Continuous-time drug effect trajectories...")
    m = _load_fig_code_module("ct_drug_effect_plots.py")
    m.make_ct_drug_effect_figure(save=True)
    print("  -> Continuous-time drug effect trajectories (time rescaled 0-1)...")
    m.make_ct_drug_effect_rescaled_figure(save=True)

    print("  -> TD-AIC difference across drugs...")
    m = _load_fig_code_module("tdaicdiff_across_drugs_plots.py")
    m.make_tdaicdiff_across_drugs_figure(save=True)

    print("  -> Bland-Altman (percent-change)...")
    m = _load_fig_code_module("bland_altman_plots.py")
    m.make_bland_altman_figure(save=True)

    print("  -> Metrics vs drugs (raw values, x6)...")
    m = _load_fig_code_module("metrics_vs_drugs_plots.py")
    m.make_all_metrics_vs_drugs_figures(save=True)

    print("  -> Diff(TD-AIC) vs metrics (6 single + 1 combined)...")
    m = _load_fig_code_module("tdaicdiff_vs_metrics_plots.py")
    m.make_single_metric_figures(save=True)
    m.make_combined_figure(save=True)

    print("  -> Metrics vs drugs, P6/P3-averaged (x6)...")
    m = _load_fig_code_module("metrics_vs_drugs_p_averaged_plots.py")
    m.make_all_metrics_vs_drugs_averaged_figures(save=True)

    print("  -> TD-AIC difference across drugs, P6/P3-averaged...")
    m = _load_fig_code_module("tdaicdiff_across_drugs_p_averaged_plots.py")
    m.make_tdaicdiff_across_drugs_averaged_figure(save=True)


def _generate_coarse_raw_data(repo_root, force=False):
    """
    Stage 0e: for each normal-cohort animal, slice the already-extracted
    full-animal raw ECG/LVP/AOP data (raw_hd_data_{animal_id}.pkl /
    raw_aop_data_{animal_id}.pkl, from Stage 0b) into coarse whole-drug-state
    windows (Nitro/Phen/Dobu -- Stage 2's confirmed scope), using REAL
    recorded timestamps from data/raw/drug_start_end_times.csv. Does not
    re-read the VBU CSVs -- just re-slices data already on disk.

    Skips animals whose expected coarse output already exists, unless
    force=True. HALTS on any error.
    """
    repo_root = Path(repo_root)
    raw_phase_root = repo_root / "data" / "processed" / "catheter_derived" / "raw_phase_data"
    drug_csv = repo_root / "data" / "raw" / "drug_start_end_times.csv"

    for animal_id in CATHETER_ANIMAL_IDS:
        animal_dir = raw_phase_root / animal_id
        raw_hd_pickle = animal_dir / f"raw_hd_data_{animal_id}.pkl"
        raw_aop_pickle = animal_dir / f"raw_aop_data_{animal_id}.pkl"

        expected_files = []
        for drug in COARSE_DRUGS:
            label = f"{animal_id}_{drug}"
            expected_files += [
                animal_dir / f"{label}_ecg_raw.pkl",
                animal_dir / f"{label}_lvp_raw.pkl",
                animal_dir / f"{label}_aop_raw.pkl",
            ]

        if all(f.exists() for f in expected_files) and not force:
            print(f"[SKIP] {animal_id} coarse raw data already exists ({len(COARSE_DRUGS)} drug states)")
            continue

        create_coarse_phase_data(drug_csv, raw_hd_pickle, animal_id, output_dir=animal_dir)
        create_coarse_aop_phase_data(drug_csv, raw_aop_pickle, animal_id, output_dir=animal_dir)
        print(f"[OK]   {animal_id} coarse raw data ({len(COARSE_DRUGS)} drug states) -> {animal_dir}")


def _generate_ct_drug_effect_data(repo_root, force=False):
    """
    Stage 0e: Stage 2's data layer -- continuous-time drug-effect trajectory
    data (per-beat + percent-change-from-baseline + rolling window=240
    average) for all six metrics, per animal x drug state. Code lives in
    ct_drug_effect_analysis/process.py; output lands in
    data/processed/ct_drug_effect/{animal_id}/.

    Skips animal-drug pairs whose output already exists (spot-checked via
    one representative file), unless force=True. HALTS on any error.
    """
    repo_root = Path(repo_root)
    raw_phase_root = repo_root / "data" / "processed" / "catheter_derived" / "raw_phase_data"
    catheter_summary_dir = repo_root / "data" / "processed" / "catheter_derived" / "summary_data"
    output_root = repo_root / "data" / "processed" / "ct_drug_effect"

    for animal_id in CATHETER_ANIMAL_IDS:
        for drug in COARSE_DRUGS:
            label = f"{animal_id}_{drug}"
            output_dir = output_root / animal_id
            check_file = output_dir / f"{label}_hr_catheter_MA.pkl"

            if check_file.exists() and not force:
                print(f"[SKIP] {label} continuous trajectory data already exists")
                continue

            process_coarse_phase(
                animal_id=animal_id,
                drug=drug,
                raw_phase_dir=raw_phase_root / animal_id,
                catheter_summary_dir=catheter_summary_dir,
                output_dir=output_dir,
            )


def main_washout_norm(repo_root):
    """
    Washout-normalized run (--norm washout). Phen and Dobu are normalized to
    their immediately preceding washout (everything else keeps its baseline
    reference). Reads the EXISTING summary pickles / per-beat CT pickles and
    writes ONLY to separate locations:
      data/processed/{impella,catheter}_derived/summary_data/washout_norm/
      data/processed/ct_drug_effect_washout_norm/
      figures_washout_norm/
    Nothing from the baseline-normalized run is regenerated or overwritten;
    significance tests are not re-run (they are normalization-independent).
    """
    from ct_drug_effect_analysis.process import process_all_coarse_phases_washout_norm

    print("=" * 60)
    print("WASHOUT-NORMALIZED RUN (existing baseline-normalized outputs untouched)")
    print("=" * 60)
    generate_all_percent_change_files(repo_root=repo_root, reference="washout")

    ct_src = repo_root / "data" / "processed" / "ct_drug_effect"
    if ct_src.exists():
        process_all_coarse_phases_washout_norm(repo_root=repo_root)
    else:
        print("[WARN] data/processed/ct_drug_effect/ not found -- skipping washout CT trajectory data; "
              "run the baseline pipeline first (stages 0e/0f) to generate the per-beat files it reads.")

    _generate_all_figures(repo_root=repo_root)
    print("\nWashout-normalized run complete -> figures_washout_norm/")


def main(repo_root, figures_dir, force_catheter=False):

    # ── Stage 0: Raw data processing ─────────────────────────────────────────
    print("=" * 60)
    print("STAGE 0: Raw data processing")
    print("=" * 60)
    process_all_animals(repo_root=repo_root)

    # ── Stage 0a: Impella-derived significance testing ───────────────────────
    print("=" * 60)
    print("STAGE 0a: Impella-derived significance testing (P3 vs P6, washout vs baseline)")
    print("=" * 60)
    _run_impella_significance_testing(repo_root=repo_root)

    # ── Stage 0b: Catheter-derived raw/phase data generation ────────────────
    print("=" * 60)
    print("STAGE 0b: Catheter-derived raw/phase data generation")
    print("=" * 60)
    _generate_catheter_raw_data(repo_root=repo_root, force=force_catheter)

    # ── Stage 0c: Catheter-derived signal processing (dp/dt, LVEDP) ─────────
    print("=" * 60)
    print("STAGE 0c: Catheter-derived signal processing")
    print("=" * 60)
    _generate_catheter_summaries(repo_root=repo_root, force=force_catheter)

    # ── Stage 0d: Catheter-derived significance testing ──────────────────────
    print("=" * 60)
    print("STAGE 0d: Catheter-derived significance testing (P3 vs P6, washout vs baseline)")
    print("=" * 60)
    _run_catheter_significance_testing(repo_root=repo_root)

    # ── Stage 0e: Coarse (whole-drug-state) raw data for continuous trajectories
    print("=" * 60)
    print("STAGE 0e: Coarse raw data (Nitro/Phen/Dobu whole-drug-state windows)")
    print("=" * 60)
    _generate_coarse_raw_data(repo_root=repo_root, force=force_catheter)

    # ── Stage 0f: Continuous-time drug-effect trajectory data (Stage 2 data) ─
    print("=" * 60)
    print("STAGE 0f: Continuous-time drug-effect trajectory data")
    print("=" * 60)
    _generate_ct_drug_effect_data(repo_root=repo_root, force=force_catheter)

    # ── Drug dose normalization ────────────────────────────────────────────
    # Runs BEFORE any plotting stage, per user instruction -- overwrites the
    # `dose` column in every already-generated summary pickle that has one
    # (catheter- and Impella-derived, normal cohort only), replacing the
    # categorical low/high/0 label with a continuous 0-1 value: per-drug
    # min-max normalized cumulative dose exposure. Always runs fresh
    # (naturally idempotent, safe to re-run) -- no skip-if-exists, this is
    # fast and deterministic from the source CSV. Placed here (after Stage
    # 0f's data generation, before Stage 0g's plotting) so any plotting code
    # -- present or future -- that wants to use the normalized dose column
    # (e.g. color-coding by dose intensity) sees the final value, not the
    # original categorical label.
    print("=" * 60)
    print("Drug dose normalization (overwriting `dose` columns)")
    print("=" * 60)
    normalize_all_dose_columns(repo_root=repo_root)

    # ── Percent-change summary files ──────────────────────────────────────────
    # Runs AFTER drug dose normalization (so the carried-through `dose` column
    # reflects the normalized 0-1 value, not the original categorical label),
    # BEFORE any plotting stage (figures will use this data, not raw values).
    # New files, does not overwrite the summary pickles it reads from.
    print("=" * 60)
    print("Percent-change summary files (catheter- and Impella-derived)")
    print("=" * 60)
    generate_all_percent_change_files(repo_root=repo_root)

    # ── Stage 0g: Final figures (fig_code/*.py) ──────────────────────────────
    print("=" * 60)
    print("STAGE 0g: Generating final figures")
    print("=" * 60)
    _generate_all_figures(repo_root=repo_root)

    # ── Stage 1: Baseline analysis ────────────────────────────────────────────
    # TODO: uncomment once written
    # from 01_baseline_analysis.process import run_baseline_analysis
    # from 01_baseline_analysis.plot import plot_baseline_analysis
    # run_baseline_analysis(repo_root=repo_root)
    # plot_baseline_analysis(figures_dir=figures_dir / "01_baseline_analysis")

    # ── Stage 2: Drug effect trajectory analysis ──────────────────────────────
    # Data layer already built and wired in above (Stages 0d/0e). Only the
    # actual figure generation remains -- deliberately deferred, see
    # ct_drug_effect_analysis/process.py's module docstring.
    # TODO: uncomment once plot.py is written
    # from ct_drug_effect_analysis.plot import plot_drug_trajectory
    # plot_drug_trajectory(figures_dir=figures_dir / "ct_drug_effect_analysis")

    # ── Stage 3: TD vs AIC across drug states ────────────────────────────────
    # TODO: uncomment once written
    # from 03_td_vs_aic_drug_states.process import run_td_vs_aic
    # from 03_td_vs_aic_drug_states.plot import plot_td_vs_aic
    # run_td_vs_aic(repo_root=repo_root)
    # plot_td_vs_aic(figures_dir=figures_dir / "03_td_vs_aic_drug_states")

    # ── Stage 4: Hemodynamic & catheter metrics vs TD-AIC diff ───────────────
    # TODO: uncomment once written
    # from 04_hemodynamic_metrics_vs_td_aic_diff.process import run_hemo_metrics
    # from 04_hemodynamic_metrics_vs_td_aic_diff.plot import plot_hemo_metrics
    # run_hemo_metrics(repo_root=repo_root)
    # plot_hemo_metrics(figures_dir=figures_dir / "04_hemodynamic_metrics_vs_td_aic_diff")

    print("\nPipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full analysis pipeline.")
    parser.add_argument(
        "--figures_dir",
        type=Path,
        default=None,
        help="Where to save figures. Defaults to {repo_root}/figures/",
    )
    parser.add_argument(
        "--force_catheter",
        action="store_true",
        help="Regenerate catheter-derived raw/phase data and summaries even if "
             "already present on disk. Default: skip animals whose expected "
             "output already exists (this stage is expensive, ~17.5 min across "
             "all 4 animals for the raw/phase step alone).",
    )
    parser.add_argument(
        "--norm",
        choices=["baseline", "washout"],
        default="baseline",
        help="Normalization reference for Phen/Dobu percent changes. 'baseline' (default) "
             "= the original, full pipeline. 'washout' = normalize Phen/Dobu to their "
             "preceding washout, using already-generated data, writing to separate "
             "folders (figures_washout_norm/, summary_data/washout_norm/, "
             "ct_drug_effect_washout_norm/) without touching the baseline outputs.",
    )
    args = parser.parse_args()

    # Must be set BEFORE any fig_code module is imported (they read it at import time).
    os.environ["NORM_MODE"] = args.norm

    repo_root = Path(__file__).resolve().parent
    if args.norm == "washout":
        main_washout_norm(repo_root=repo_root)
        raise SystemExit(0)
    figures_dir = args.figures_dir or repo_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    main(repo_root=repo_root, figures_dir=figures_dir, force_catheter=args.force_catheter)