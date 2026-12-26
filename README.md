# Code for "The accumulation and decay of career memory"

This repository holds the analysis code of the paper. It contains the scripts that produced the
numbers, tables and figures; it does not contain data.

## Data

The employment histories come from the People Data Labs résumé data, obtained under license through
the Dewey platform (2026-05 release). The license does not allow the records to be redistributed, so
neither the raw files nor any table derived from individual records is included here. The scripts
expect the raw files under `data/raw/` in the layout of the Dewey release
(`experience/`, `skill/`, `education/`, `major/`, `location/`).

## Requirements

- Python 3.11 with the packages in `requirements.txt`
- the DuckDB command-line client (the SQL files are run with `duckdb < file.sql`)
- a SLURM cluster for the extraction steps on the full records (`*.slurm`); the estimation scripts
  run on one machine

## Layout and settings

All scripts live in `scripts/` and are run from the project root. Paths come from
`scripts/utils/paths.py`: `JOB_SHARED_ENV=local` (default) or `hpc` chooses the project root. The SQL
and SLURM files of the cluster steps write absolute paths of the form `/scratch/USER/shared/job_shared`
and the allocation `YOUR_ALLOCATION`; set both to your own before running.

Environment variables used by the estimation scripts:

| Variable | Meaning |
|---|---|
| `JOB_OUTPUTS_DIR` | output tree: `outputs` (records as reported), `outputs_clean` (cleaned records), `outputs_feasible` (final estimates) |
| `JOB_DROP_BLOCKED=1` | leave out of each choice set the industries a switch could not be recorded as entering |
| `JOB_SAMPLE` | sample of workers: empty (main sample), `_b1`, `_b2`, `_b3` (three further samples) |
| `JOB_DROP_UNEMP=1` | role analyses without the records labeled "unemployed" |
| `JOB_OFFSETS=1` | `149_kernel_fit.py` with the alternative offsets added to the two durations |
| `JOB_NBOOT`, `JOB_NPROC`, `JOB_NULLS_WORKERS` | number of bootstrap draws and of parallel workers |

## Pipeline

The file names start with a number; within a stage the scripts run in the order listed.

### 1. Raw files to interim tables (cluster, DuckDB)

| File | Output |
|---|---|
| `run_pipeline_00_to_04.sh`, `submit_pipeline.slurm` | run the four SQL files below |
| `01_experience_us.sql` | US job records with place of work |
| `02_skill_us.sql`, `03_education_us.sql`, `04_major_us.sql` | skills, education records and majors of the same workers |
| `40_industry_year_skill.sql` (`submit_40_41.slurm`) | number of workers reporting each skill, by industry and year |
| `106_dist_fix.sql` (`submit_106.slurm`) | directed skill distance between industries |
| `134_major_cip_map.py` | majors mapped to CIP families |

### 2. Cleaning of overlapping records and extraction (cluster, DuckDB)

| File | Output |
|---|---|
| `145_spells.sql`, `145_spells.sh`, `145_spells.slurm`, `145b_spells_collect.sql` | non-overlapping industry spells; switches and flows for 2008–2024 |
| `156_dated_clean.sql`, `156_dated_clean.slurm` | cleaned, dated job sequence of every worker |
| `157_clean_extracts.sql`, `157_clean_extracts.slurm` | the destination-choice sample and three further samples (one fifth of the workers each); also runs `125_pnew_fullhist.sql` (exploration counts on all workers) and `131_flow_tables.sql` (flow matrices) |
| `156b_jobs_clean.sql`, `160_clean_upstream.slurm` | cleaned job table; reruns `121_b2v3_runs.sql`, `114_hpc_extract.sql`, `98_yearly_tensors.sql`, `99_person_year.sql` on it |
| `153_clean_fig1.sql`, `154_person_summary_clean.sql`, `154_person_assemble.sql`, `153_clean.slurm` | on the spells of 145: flow matrices, exploration counts by group, industries held after n switches on all workers; one row of counts per worker |
| `135_heterogeneity.sql`, `135_heterogeneity_clean.slurm` | exploration counts within groups of workers and switches |
| `161_company_attr.sql`, `161_company_attr.slurm` | employer attributes |
| `152_person_summary.*`, `152_person_assemble.sql` | record counts before cleaning |
| `173_recorded_exit.sql` | how each spell ended (recorded end, cut, open) |
| `175_text_counts.sql` | counts quoted in the text |
| `182_blocked_pairs_keys.sql`, `182_blocked_pairs.sql`, `182_blocked_pairs.slurm` | for each switch, the industries it could not be recorded as entering |
| `148_nulls_blocked.sql`, `148_nulls.sql`, `148_nulls.sh`, `148_nulls_feasible.slurm` | tables for the two tests of order and timing, on all workers |

### 3. Estimation on the cleaned records (`JOB_OUTPUTS_DIR=outputs_clean`)

Driver: `158_clean_pipeline.sh`.

| File | Result |
|---|---|
| `125_pnew_fit.py` | exploration law for industries, P_new(S) |
| `133_functional_form.py` | comparison of functional forms, fitting range, industries held after n switches |
| `135_heterogeneity_fit.py` | exploration law within groups |
| `164_clock_table.py` | exploration by career age and by industries held |
| `163_role_tables.py` | role hierarchy scores, career stage |
| `127_role_ladder_v2.py` | role-choice model by career stage |
| `178_role_growth_check.py` | role scores against the growth of roles |
| `role_return/s1_vocab_stickiness.py`, `s2_prior_features.py`, `s3_clogit_curve.py` | return to a previously held role |

### 4. Final estimation (`JOB_OUTPUTS_DIR=outputs_feasible JOB_DROP_BLOCKED=1`)

Driver: `183_feasible_pipeline.sh <stage>` (cluster wrapper: `183_hpc_python.slurm`). The stage `seed`
copies `outputs_clean/`; the other stages are listed in the header of the script.

| File | Result |
|---|---|
| `108_canonical_fits.py` | choice sets of the destination-choice model |
| `126_boomerang_or.py` | return odds ratio, with and without moves to a former employer; by year |
| `142_return_shares.py` | which earlier industry a return goes to (order of leaving, share of time) |
| `173_recorded_exit_fit.py` | return odds ratio by how the earlier spell ended |
| `128_controls_noboom.py` | controls for preference and education |
| `169_role_memory_tables.py` | return odds ratio by role held in the earlier industry |
| `138_b_summary.py` | main estimates in the four samples |
| `147_kernel_empirical.py` | return odds ratio by years since leaving, without a functional form |
| `149_kernel_fit.py` | functional forms of the memory kernel (run a second time with `JOB_OFFSETS=1`) |
| `150_kernel_one_exponent.py` | the two-parameter kernel against freely estimated cells |
| `151_kernel_exploration.py` | exploration implied by the kernel |
| `162_kernel_by_group.py`, `167_kernel_by_industry.py` | kernel within groups and by previously held industry |
| `177_kernel_grid.py`, `179_kernel_grid_sqrt2.py` | odds ratios on a grid of time away and time spent |
| `159_kernel_bootstrap.py` | bootstrap over workers (confidence intervals) |
| `174_kernel_law_figure.py` | odds ratios in 24 cells of time away and time spent against the kernel |
| `148_nulls.py` | the two tests of order and timing (shuffled order; next move after industry B) |
| `181_blocked_options_keys.sql`, `181_blocked_options.sql`, `181_blocked_options.slurm` | previously held industries in the kernel choice sets that a switch could not be recorded as returning to (the second file runs on the cluster) |
| `180_kernel_deviations.py` | where the kernel departs from the grid estimates |
| `165_before_after.py`, `184_before_after.py` | main estimates on the records as reported and on the cleaned records; before and after leaving out blocked industries |

### 5. Tables and figures

| File | Output |
|---|---|
| `155_build_pack_v2.py` (runs `130_build_results_pack.py`) | one folder of result tables, read by the three scripts below |
| `172_si_tables.py` | all SI tables and the numbers quoted in the SI, as LaTeX |
| `185_fig_memory.py` | main-text figure on returns to earlier industries |
| `186_fig_kernel.py` | main-text figure on the memory kernel |

## Notes

- `scripts/utils/` holds the shared code: paths, the conditional logit (`clogit.py`,
  `clogit_cells.py`), sampling of workers, the blocked industries and the figure style.
- Some scripts are older steps that later scripts still read from and that are not reported in the
  paper: `99_person_year.sql`, `100_simulate_eval.py`, `171_exit_law_fit.py`, `120_replay_edu.py`,
  `124_top3.py`, `143_next_role_topk.py`, `111_walkforward_person.py`, `129_role_recency_w.py`,
  `166_kernel_prediction.py`, `96F_mij_full.sql`, `97_full_aggregates.py`, `62_industry_wage.sql`,
  `82_traj_features.sql`, `83_person_major.sql`, `50_annual_transitions.sql`,
  `70_gravity_exog_mass.sql`, `60_download_bls.py`, `61_bls_singlefile.sh`, `109_model_joint.py`.
- `41_spec_dasym_annual.py` and `96_mij_stock.sql` are run by `submit_40_41.slurm` and
  `submit_95_96.slurm`; their outputs are not used in the paper.
- The `*.slurm` and `*.sh` files that carry the number of an SQL file (for example
  `submit_107.slurm`, `131_flow_tables.slurm`, `125_pnew_fullhist.sh`) run that SQL file.
  `136_sample_b.slurm` extracts the three further samples from the records as reported and
  `136_run_b_fits.sh` re-estimates the main numbers on them.
- Four tables are read from `slides/data/`, where copies of cluster outputs were kept:
  `industry_wage_yearly.csv` (62), `traj_features.parquet` (82), `person_major.parquet` (83) and
  `gravity_full.csv` (industry pairs with skill distances, from the step-70 experiment).
- The comparison on the records as reported uses the same estimation scripts with the default
  output tree, on the extracts written by `95F_dated_full.sql`, `107_canonical_extract.sql`,
  `95_e4_dated.sql` and `136_sample_b_extract.sql`.
- The three scripts in `scripts/role_return/` use fixed paths and are kept as they were run.
- `185_fig_memory.py` and `186_fig_kernel.py` draw the figures on returns and on the memory kernel
  from the result tables; the published versions of the two figures were restyled from the same
  tables. The scripts for the figures on exploration and on the role hierarchy, and for the SI
  figures, are not in this repository yet.

## License

The code is released under the MIT License (see `LICENSE`). The license covers the code only; the
data remain under the terms of the provider.
