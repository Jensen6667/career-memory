"""Paths of the project. Local machine or cluster, chosen by the environment variable JOB_SHARED_ENV.

Usage:
    from utils.paths import RAW, INTERIM, PROCESSED, OUTPUTS, FIGURES, LOGS
    df.to_parquet(INTERIM / "01_experience_merged" / "experience_merged.parquet")

Choosing the environment:
    local Windows machine (default): unset, or JOB_SHARED_ENV=local
    cluster                        : export JOB_SHARED_ENV=hpc
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = os.environ.get("JOB_SHARED_ENV", "local").lower()

if ENV == "hpc":
    ROOT = Path("/scratch/USER/shared/job_shared")
elif ENV == "local":
    ROOT = Path(r"C:\job_shared")
else:
    raise ValueError(f"JOB_SHARED_ENV must be 'local' or 'hpc', got {ENV!r}")

DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"

SCRIPTS = ROOT / "scripts"
# JOB_OUTPUTS_DIR=outputs_clean reruns the pipeline on the cleaned records: every
# script then reads and writes under that folder, which is seeded with the cleaned samples.
OUTPUTS = ROOT / os.environ.get("JOB_OUTPUTS_DIR", "outputs")
FIGURES = ROOT / "figures"
DOCS = ROOT / "docs"
LOGS = ROOT / "logs"

RAW_EXPERIENCE = RAW / "experience"
RAW_SKILL = RAW / "skill"
RAW_EDUCATION = RAW / "education"
RAW_MAJOR = RAW / "major"
RAW_LOCATION = RAW / "location"


def interim_dir(script_stem: str) -> Path:
    """Interim sub-folder for a script name (e.g. '01_experience_merged'); created if missing."""
    p = INTERIM / script_stem
    p.mkdir(parents=True, exist_ok=True)
    return p


def outputs_dir(script_stem: str) -> Path:
    """Outputs sub-folder for a script name; created if missing."""
    p = OUTPUTS / script_stem
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    print(f"JOB_SHARED_ENV = {ENV}")
    print(f"ROOT           = {ROOT}")
    print(f"RAW            = {RAW}")
    print(f"INTERIM        = {INTERIM}")
    print(f"PROCESSED      = {PROCESSED}")
    print(f"OUTPUTS        = {OUTPUTS}")
    print(f"FIGURES        = {FIGURES}")
    print(f"LOGS           = {LOGS}")
