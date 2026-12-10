"""Check that dataset/ has the folder layout train.py, test.py and eval/main.py read.

Run from the repo root:  python repro/check_dataset.py [--data_dir ./dataset]
Exits with code 1 and lists every problem if anything is missing or mismatched.
"""
import argparse
import os
import sys

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')
TRAIN_KINDS = ['img', 'depth', 'gt', 'mask', 'gray', 'rgb-lab', 'depth-lab']
TEST_KINDS = ['img', 'depth', 'gt', 'rgb-lab', 'depth-lab']
PAPER_TRAIN_COUNT = 1485 + 700  # NJU2K + NLPR


def stems(folder):
    return {os.path.splitext(f)[0] for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)}


def compare(label, folders, problems):
    sets = {k: stems(p) for k, p in folders.items()}
    ref_kind = 'img'
    ref = sets[ref_kind]
    print(f'  {label}: {len(ref)} images')
    for kind, s in sets.items():
        if kind == ref_kind:
            continue
        if s != ref:
            missing, extra = ref - s, s - ref
            problems.append(f'{label}/{kind}: {len(s)} files, {len(missing)} missing vs img '
                            f'(e.g. {sorted(missing)[:3]}), {len(extra)} extra (e.g. {sorted(extra)[:3]})')
    return len(ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='./dataset')
    d = ap.parse_args().data_dir
    problems = []

    train = os.path.join(d, 'train_data')
    print('train_data:')
    absent = [k for k in TRAIN_KINDS if not os.path.isdir(os.path.join(train, k))]
    if absent:
        problems.append(f'train_data is missing folders: {absent}')
        if os.path.isdir(train):
            print('  found:', sorted(os.listdir(train)))
    else:
        n = compare('train_data', {k: os.path.join(train, k) for k in TRAIN_KINDS}, problems)
        if n != PAPER_TRAIN_COUNT:
            problems.append(f'train_data has {n} images; the paper uses {PAPER_TRAIN_COUNT}')

    test = os.path.join(d, 'test_data')
    print('test_data:')
    absent = [k for k in TEST_KINDS if not os.path.isdir(os.path.join(test, k))]
    if absent:
        problems.append(f'test_data is missing folders: {absent}')
        if os.path.isdir(test):
            print('  found:', sorted(os.listdir(test)))
    else:
        names = sorted(os.listdir(os.path.join(test, 'img')))
        for kind in TEST_KINDS[1:]:
            other = sorted(os.listdir(os.path.join(test, kind)))
            if other != names:
                problems.append(f'test_data/{kind} datasets {other} differ from test_data/img {names}')
        for name in names:
            folders = {k: os.path.join(test, k, name) for k in TEST_KINDS}
            if all(os.path.isdir(p) for p in folders.values()):
                compare(f'test_data/{name}', folders, problems)
        if len(names) != 9:
            problems.append(f'{len(names)} test datasets found; the paper reports 9: {names}')

    if problems:
        print('\nPROBLEMS:')
        for p in problems:
            print(' -', p)
        sys.exit(1)
    print('\nOK: layout matches what the code reads.')


if __name__ == '__main__':
    main()
