import os

import numpy as np

from dataset import (CLASSES, IMG_SIZE, build_dataset, denormalize_box, get_label, load_or_build, normalize_box,
                     parse_annotation, split_dataset)

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, 'RDD2022_China_Drone')


def test_box_round_trip():
    box = [14, 70, 198, 99]
    assert denormalize_box(normalize_box(box, 512, 512), 512, 512) == box


def test_get_label():
    assert get_label('D00') == 0
    assert get_label('Repair') == len(CLASSES) - 1
    assert get_label('Block crack') == -1


def test_parse_annotation_real_file():
    name, label, boxes = parse_annotation(os.path.join(DATASET, 'annotations', 'xmls', 'China_Drone_000001.xml'))
    assert name == 'China_Drone_000001.jpg'
    assert label == get_label('D10')
    assert len(boxes) == 12 and all(0 <= v <= 1 for v in boxes)


def make_mini_dataset(root, n=3):
    """Copy the first n annotations and their images into root."""
    (root / 'annotations' / 'xmls').mkdir(parents=True)
    (root / 'images').mkdir()
    for i in range(n):
        stem = f'China_Drone_{i:06d}'
        src = os.path.join(DATASET, 'annotations', 'xmls', stem + '.xml')
        (root / 'annotations' / 'xmls' / (stem + '.xml')).write_bytes(open(src, 'rb').read())
        img = os.path.join(DATASET, 'images', stem + '.jpg')
        (root / 'images' / (stem + '.jpg')).write_bytes(open(img, 'rb').read())


def test_build_dataset_shapes(tmp_path):
    make_mini_dataset(tmp_path)
    X, Y, B = build_dataset(str(tmp_path))
    assert X.shape[1:] == (IMG_SIZE, IMG_SIZE, 3) and X.dtype == np.uint8 and B.shape[1] == 12
    assert len(X) == len(Y) == len(B) and set(Y) <= set(range(len(CLASSES)))


def test_load_or_build_writes_then_reads_cache(tmp_path):
    make_mini_dataset(tmp_path / 'data')
    cache = tmp_path / 'cache.npz'
    first = load_or_build(str(tmp_path / 'data'), str(cache))
    assert cache.exists()
    second = load_or_build('does-not-exist', str(cache))  # must come from the cache alone
    for a, b in zip(first, second):
        assert np.array_equal(a, b)


def test_split_dataset_is_stratified_and_repeatable():
    labels = np.repeat(np.arange(len(CLASSES)), 20)
    images = np.zeros((len(labels), 2, 2, 3), np.uint8)
    boxes = np.zeros((len(labels), 12))
    X_tr, X_te, L_tr, L_te, B_tr, B_te = split_dataset(images, labels, boxes)
    assert len(X_te) == 20 and L_te.shape == (20, len(CLASSES))
    assert (L_te.sum(0) == 4).all()  # every class gets 20% of its images in the test set
    assert np.array_equal(L_te, split_dataset(images, labels, boxes)[3])
