# Sample-tag switch for robustness experiment B.
#   JOB_SAMPLE=''     canonical extraction (95F parts 0-1, 107_canonical)
#   JOB_SAMPLE=_b1    136 shard b1 (parts 2-3), _b2 (parts 4-5), _b3 (parts 6-7)
#   JOB_DROP_UNEMP=1  drop every record whose role is 'unemployed' in the role analyses
import os

TAG = os.environ.get('JOB_SAMPLE', '')
DROP_UNEMP = os.environ.get('JOB_DROP_UNEMP', '') == '1'
SEED_OFFSET = 0 if not TAG else sum(map(ord, TAG))


def tagged(name):
    return f'{name}{TAG}' + ('_noUnemp' if DROP_UNEMP else '')


def moves20_path(OUTPUTS):
    return OUTPUTS / f'107_canonical{TAG}' / 'moves20.parquet'
