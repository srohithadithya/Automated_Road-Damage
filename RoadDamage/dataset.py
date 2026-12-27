"""RDD2022 dataset helpers: turn XML annotations + images into arrays the models use."""
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np

CLASSES = ['D00', 'D10', 'D20', 'D40', 'Repair']
IMG_SIZE = 128   # the saved models take 128x128x3 input
MAX_BOXES = 3    # 3 boxes x 4 values = the 12 box outputs of the saved models


def normalize_box(bbox, w, h):
    """[xmin, ymin, xmax, ymax] in pixels -> (x_center, y_center, width, height) in 0..1."""
    xmin, ymin, xmax, ymax = bbox
    return ((xmin + xmax) / 2 / w, (ymin + ymax) / 2 / h, (xmax - xmin) / w, (ymax - ymin) / h)


def denormalize_box(bbox, w, h):
    """(x_center, y_center, width, height) in 0..1 -> [xmin, ymin, xmax, ymax] in pixels."""
    xc, yc, bw, bh = bbox
    half_w, half_h = bw * w / 2, bh * h / 2
    return [int(xc * w - half_w), int(yc * h - half_h), int(xc * w + half_w), int(yc * h + half_h)]


def get_label(name):
    """Class index of a damage name, or -1 if it is not one of CLASSES."""
    return CLASSES.index(name) if name in CLASSES else -1


def parse_annotation(xml_path):
    """Return (image filename, class label of the first object, flat list of 12 box values)."""
    root = ET.parse(xml_path).getroot()
    objects = root.findall('object')
    w = float(root.find('size/width').text)
    h = float(root.find('size/height').text)
    boxes = [0.0] * (MAX_BOXES * 4)
    for i, obj in enumerate(objects[:MAX_BOXES]):
        coords = [float(obj.find(f'bndbox/{k}').text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        boxes[i * 4:i * 4 + 4] = normalize_box(coords, w, h)
    label = get_label(objects[0].find('name').text.strip()) if objects else -1
    return root.find('filename').text, label, boxes


def build_dataset(root_dir):
    """Read every annotated image under root_dir; skip images with no known damage class."""
    ann_dir = os.path.join(root_dir, 'annotations', 'xmls')
    img_dir = os.path.join(root_dir, 'images')
    images, labels, boxes = [], [], []
    for name in sorted(os.listdir(ann_dir)):
        if not name.endswith('.xml'):
            continue
        img_name, label, bb = parse_annotation(os.path.join(ann_dir, name))
        img = cv2.imread(os.path.join(img_dir, img_name))
        if img is None or label < 0:
            continue
        images.append(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
        labels.append(label)
        boxes.append(bb)
    return np.asarray(images, dtype=np.uint8), np.asarray(labels, dtype=np.int32), np.asarray(boxes)
