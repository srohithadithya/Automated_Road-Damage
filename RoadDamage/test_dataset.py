import os

import numpy as np

from dataset import CLASSES, IMG_SIZE, build_dataset, denormalize_box, get_label, normalize_box, parse_annotation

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


def test_build_dataset_matches_cached_format(tmp_path):
    # tiny copy of the dataset: 3 annotations + their images
    (tmp_path / 'annotations' / 'xmls').mkdir(parents=True)
    (tmp_path / 'images').mkdir()
    for i in range(3):
        stem = f'China_Drone_{i:06d}'
        src = os.path.join(DATASET, 'annotations', 'xmls', stem + '.xml')
        (tmp_path / 'annotations' / 'xmls' / (stem + '.xml')).write_bytes(open(src, 'rb').read())
        img = os.path.join(DATASET, 'images', stem + '.jpg')
        (tmp_path / 'images' / (stem + '.jpg')).write_bytes(open(img, 'rb').read())
    X, Y, B = build_dataset(str(tmp_path))
    cached_X = np.load(os.path.join(HERE, 'model', 'X1.npy'), mmap_mode='r')
    assert X.shape[1:] == cached_X.shape[1:] == (IMG_SIZE, IMG_SIZE, 3)
    assert X.dtype == np.uint8 and B.shape[1] == 12
    assert len(X) == len(Y) == len(B) and set(Y) <= set(range(len(CLASSES)))
