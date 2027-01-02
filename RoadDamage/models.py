"""The three compared classifiers: definitions, training, and loading of saved weights.

Run `python models.py` to train any model whose weights file is missing and print its test scores.
"""
import os
import pickle

from tensorflow.keras import Model, layers
from tensorflow.keras.applications import VGG16, MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from dataset import CLASSES, IMG_SIZE, MAX_BOXES

N_BOX = MAX_BOXES * 4
SHAPE = (IMG_SIZE, IMG_SIZE, 3)
EPOCHS = 20


def heads(features):
    """Box-regression and class heads shared by the transfer-learning models."""
    bb = layers.Dense(16, activation="relu")(features)
    bb = layers.Dense(8, activation="relu")(bb)
    bb = layers.Dense(8, activation="relu")(bb)
    bb = layers.Dense(N_BOX, activation="sigmoid", name="bounding_box")(bb)
    cls = layers.Dense(16, activation="relu")(features)
    cls = layers.Dropout(0.5)(cls)
    cls = layers.Dense(8, activation="relu")(cls)
    cls = layers.Dropout(0.5)(cls)
    cls = layers.Dense(len(CLASSES), activation="softmax", name="class_label")(cls)
    return [bb, cls]


def build_yolov5(pretrained=True):
    """Baseline: small CNN trained from scratch."""
    inp = layers.Input(SHAPE)
    x = layers.Rescaling(1 / 255)(inp)
    for filters in (32, 64):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dense(512, activation="relu")(x)
    bb = layers.Dense(N_BOX, name="bounding_box")(x)
    cls = layers.Dense(len(CLASSES), activation="softmax", name="class_label")(x)
    return Model(inp, [bb, cls], name="yolov5_baseline")


def build_yolov7(pretrained=True):
    """Proposed: frozen ImageNet MobileNetV2 backbone + heads."""
    inp = layers.Input(SHAPE)
    x = layers.Lambda(lambda t: t[..., ::-1])(inp)       # images are BGR (OpenCV); MobileNetV2 expects RGB
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)         # MobileNetV2 expects pixels in [-1, 1]
    base = MobileNetV2(weights="imagenet" if pretrained else None, include_top=False, input_shape=SHAPE)
    base.trainable = False
    return Model(inp, heads(layers.Flatten()(base(x, training=False))), name="yolov7_mobilenetv2")


def build_yolov8(pretrained=True):
    """Extension: frozen ImageNet VGG16 backbone + heads."""
    inp = layers.Input(SHAPE)
    # VGG16 expects BGR minus the ImageNet channel means, which is what OpenCV images already are
    x = layers.Normalization(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0])(inp)
    base = VGG16(weights="imagenet" if pretrained else None, include_top=False, input_shape=SHAPE)
    base.trainable = False
    return Model(inp, heads(layers.Flatten()(base(x, training=False))), name="yolov8_vgg16")


MODELS = {  # name shown in the app -> (builder, weights file)
    "YoloV5": (build_yolov5, "model/v5.weights.h5"),
    "YoloV7": (build_yolov7, "model/v7.weights.h5"),
    "YoloV8": (build_yolov8, "model/v8.weights.h5"),
}


def get_model(name, train=None, log=print):
    """Load the saved model, or train it on train=(images, onehot_labels, boxes) if no weights exist."""
    build, path = MODELS[name]
    if os.path.exists(path):
        model = build(pretrained=False)
        model.load_weights(path)
        return model
    if train is None:
        raise FileNotFoundError(f"{path} not found; train the model first (python models.py).")
    images, onehot, boxes = train
    log(f"Training {name} for up to {EPOCHS} epochs, this can take several minutes...\n")
    model = build(pretrained=True)
    model.compile(Adam(1e-3), loss={"bounding_box": "mse", "class_label": "categorical_crossentropy"},
                  metrics={"class_label": "accuracy"})
    # validation comes from the training set, so the test set stays unseen until evaluation
    stop = EarlyStopping(monitor="val_class_label_accuracy", mode="max", patience=5, restore_best_weights=True)
    hist = model.fit(images, {"bounding_box": boxes, "class_label": onehot}, validation_split=0.2,
                     epochs=EPOCHS, batch_size=32, callbacks=[stop], verbose=2)
    clean = build(pretrained=False)  # uncompiled copy, so the file holds weights only, not optimizer state
    clean.set_weights(model.get_weights())
    clean.save_weights(path)
    with open(path.replace(".weights.h5", "_history.pckl"), "wb") as f:
        pickle.dump(hist.history, f)
    return model


if __name__ == "__main__":
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    from dataset import load_or_build, split_dataset

    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    X_tr, X_te, L_tr, L_te, B_tr, B_te = split_dataset(*load_or_build("RDD2022_China_Drone", "model/dataset.npz"))
    for name in MODELS:
        pred = get_model(name, train=(X_tr, L_tr, B_tr)).predict(X_te, verbose=0)[1].argmax(1)
        true = L_te.argmax(1)
        print(f"{name}: accuracy {accuracy_score(true, pred):.3f}, "
              f"macro F1 {f1_score(true, pred, average='macro'):.3f}, predicted {np.bincount(pred, minlength=5)}")
