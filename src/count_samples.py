"""Count the images of each dataset per stage, split and class.

Used for the per-dataset, per-class tables of the article (review item 28) and
for the number of images excluded from each labeling scheme (item 27).

Usage, from the root of this repository (with the data in data/, as in
training):

    python src/count_samples.py

The images are not read. The script builds the same datasets used in training
(same classes, splits, seed and label maps of step_pretrain.py and
step_downstream.py) and only counts their samples. It saves
log/sample_counts.csv (long format, one row per stage, dataset, LUAC
sub-collection, split, original label and class) and prints the summary tables.
Send the CSV and the printed output back for the article.
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import list_images_recursive  # noqa: E402
from concat_datasets import BETHESDA_LABEL_MAPS, MORPHOLOGICAL_LABEL_MAPS  # noqa: E402
from step_pretrain import _build_dataset  # noqa: E402
from step_downstream import _datasets  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset names as written in the article.
NAMES = {
    'SIPaKMeDDataset': 'SIPaKMeD',
    'HerlevDataset': 'Herlev',
    'CPSMI2025Dataset': 'CPSMI2025',
    'HiCervixDataset': 'HiCervix',
    'MendeleyLBCDataset': 'Mendeley LBC',
    'BTMDataset': 'BMT',
    'PapicitoDataset': 'LUAC',
}
LABEL_MAPS = {'bethesda': BETHESDA_LABEL_MAPS, 'morphological': MORPHOLOGICAL_LABEL_MAPS}
EXCLUDED = 'EXCLUDED'

# Totals of Table 3 of the article (train, valid, test), checked at the end.
EXPECTED = {
    'pretraining': {'train': 36007, 'valid': 4893},
    'bethesda': {'train': 26055, 'valid': 3603, 'test': 7447},
    'morphological': {'train': 33312, 'valid': 4592, 'test': 9597},
}


def _rows(dataset, stage, split, label_map=None):
    """One row per sample of a raw dataset (before label remapping)."""
    name = NAMES[type(dataset).__name__]
    for path, raw_label in dataset.samples:
        subcollection = Path(path).relative_to(dataset.path).parts[0] if name == 'LUAC' else ''
        if label_map is None:
            label = ''
        else:
            label = label_map[raw_label] if label_map[raw_label] is not None else EXCLUDED
        yield stage, name, subcollection, split, raw_label, label


def collect(data_root, configs):
    test_size = float(configs['DATA']['TEST_SIZE'])
    validation_size = float(configs['PRETRAINING']['VALIDATION_SIZE'])
    rows = []

    for split in ('train', 'valid'):
        concat = _build_dataset(split, data_root, configs, None, test_size, validation_size)
        for dataset in concat.datasets:
            rows.extend(_rows(dataset, 'pretraining', split))

    for schema in ('bethesda', 'morphological'):
        splits = dict(zip(('train', 'valid', 'test'),
                          _datasets(schema, data_root, configs, None, test_size, validation_size)[:3]))
        for split, concat in splits.items():
            for remapped in concat.datasets:
                raw = remapped.dataset
                label_map = LABEL_MAPS[schema][type(raw).__name__]
                new_rows = list(_rows(raw, schema, split, label_map))
                kept = sum(row[-1] != EXCLUDED for row in new_rows)
                assert kept == len(remapped), (schema, split, NAMES[type(raw).__name__], kept, len(remapped))
                rows.extend(new_rows)

    columns = ['stage', 'dataset', 'subcollection', 'split', 'original_label', 'class']
    return (pd.DataFrame(rows, columns=columns)
            .groupby(columns, dropna=False).size().rename('n').reset_index())


def luac_ignored_folders(data_root, configs):
    """Images in the LUAC folders skipped by the loader (copies of the other classes)."""
    outras = data_root / configs['PATH_PAPICITO'] / 'Outras' / 'imagens'
    rows = []
    for folder in sorted(p for p in outras.iterdir() if p.is_dir()):
        if folder.name.strip().lower().replace('_', ' ') == 'todas juntas':
            rows.append({
                'folder': folder.name,
                'images': len(list_images_recursive(folder)),
                'skipped_by_loader': folder.name.strip().lower() == 'todas juntas',
            })
    return pd.DataFrame(rows)


def _pivot(df, index, columns):
    table = df.pivot_table(index=index, columns=columns, values='n', aggfunc='sum', fill_value=0)
    table['Total'] = table.sum(axis=1)
    table.loc['Total'] = table.sum(axis=0)
    return table


def report(counts, ignored):
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 50)
    pd.set_option('display.max_rows', 500)

    def section(title):
        print(f'\n{"=" * 80}\n{title}\n{"=" * 80}')

    used = counts[counts['class'] != EXCLUDED]

    section('1. Totals per stage and split (Table 3 of the article)')
    totals = used.pivot_table(index='stage', columns='split', values='n', aggfunc='sum', fill_value=0)
    print(totals)
    for stage, expected in EXPECTED.items():
        for split, n in expected.items():
            got = int(totals.loc[stage, split])
            print(f'  {"OK " if got == n else "DIFF"} {stage}/{split}: {got} (article: {n})')

    section('2. Pre-training: images per dataset and split')
    print(_pivot(counts[counts['stage'] == 'pretraining'], 'dataset', 'split'))

    for schema in ('bethesda', 'morphological'):
        part = used[used['stage'] == schema]
        section(f'3. Fine-tuning, {schema} scheme: images per dataset and class')
        for split in ('train', 'valid', 'test'):
            print(f'\n-- {split}')
            print(_pivot(part[part['split'] == split], 'dataset', 'class'))
        print('\n-- all splits')
        print(_pivot(part, 'dataset', 'class'))

    section('4. Images excluded from each scheme (per dataset, split and original label)')
    excluded = counts[counts['class'] == EXCLUDED]
    if excluded.empty:
        print('none')
    else:
        print(_pivot(excluded, ['stage', 'dataset', 'original_label'], 'split'))

    section('5. LUAC: images per sub-collection and original label (all splits)')
    luac = counts[(counts['stage'] == 'morphological') & (counts['dataset'] == 'LUAC')]
    print(_pivot(luac, ['subcollection', 'original_label'], 'split'))

    section('6. LUAC folders with copies of the other classes, not used')
    print(ignored.to_string(index=False) if not ignored.empty else 'none found')


def main():
    configs = yaml.safe_load((Path(__file__).with_name('configs.yaml')).read_text())
    data_root = PROJECT_ROOT / configs['PROJECT_DATA']
    log_root = PROJECT_ROOT / configs['PROJECT_LOG']
    log_root.mkdir(parents=True, exist_ok=True)

    counts = collect(data_root, configs)
    ignored = luac_ignored_folders(data_root, configs)
    output = log_root / 'sample_counts.csv'
    counts.to_csv(output, index=False)
    report(counts, ignored)
    print(f'\nSaved {output}')


if __name__ == '__main__':
    main()
