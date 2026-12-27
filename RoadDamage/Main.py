import os
import pickle
import tkinter
from tkinter import END, Button, Label, Scrollbar, Text, filedialog

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from ultralytics import YOLO

from dataset import CLASSES, IMG_SIZE, build_dataset, denormalize_box

# All paths below are relative to this folder, so the app works from any working directory.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = "RDD2022_China_Drone"
CONFIDENCE = 0.3

data = labels = bboxes = None                    # full dataset
trainImages = testImages = None                  # split
trainLabels = testLabels = trainBBoxes = testBBoxes = None
yolov8_model = None
metrics = {}                                     # algorithm -> {Accuracy, Precision, Recall, F1 Score}


def show(msg, clear=True):
    if clear:
        text.delete('1.0', END)
    text.insert(END, msg)
    text.update_idletasks()


def need(value, step):
    """Return True if the previous step has run, else tell the user which button to press."""
    if value is None:
        show(f"Please run '{step}' first.\n")
        return False
    return True


def UploadDataset():
    global data, labels, bboxes
    folder = filedialog.askdirectory(initialdir=".") or DATASET_DIR
    show(f"{folder} loaded\n\n")
    if os.path.exists("model/X1.npy"):  # images already processed: load the cache
        data = np.load('model/X1.npy')
        labels = np.load('model/Y1.npy')
        bboxes = np.load('model/Z1.npy')
    else:
        if not os.path.isdir(os.path.join(folder, 'annotations', 'xmls')):
            show(f"{folder} has no annotations/xmls folder. Select the RDD2022_China_Drone folder.\n")
            return
        show("Processing images, this can take a while...\n", clear=False)
        data, labels, bboxes = build_dataset(folder)
        np.save('model/X1.npy', data)
        np.save('model/Y1.npy', labels)
        np.save('model/Z1.npy', bboxes)
    show("Dataset images loaded\n", clear=False)
    show(f"Total images found in dataset : {data.shape[0]}\n", clear=False)


def PreprocessDataset():
    if not need(data, "Upload Dataset"):
        return
    idx = min(55, len(data) - 1)
    sample = cv2.resize(data[idx], (512, 512))
    box = bboxes[idx]
    for i in range(0, len(box), 4):  # draw every box stored for this image
        if box[i + 2] > 0:
            xmin, ymin, xmax, ymax = denormalize_box(box[i:i + 4], 512, 512)
            cv2.rectangle(sample, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
    show("Dataset images are preprocessed")
    plt.imshow(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
    plt.title(f"Sample: {CLASSES[labels[idx]]}")
    plt.show()


def split():
    global trainImages, testImages, trainLabels, testLabels, trainBBoxes, testBBoxes
    if not need(data, "Upload Dataset"):
        return
    onehot = to_categorical(labels, num_classes=len(CLASSES))
    (trainImages, testImages, trainLabels, testLabels, trainBBoxes, testBBoxes) = train_test_split(
        data, onehot, bboxes, test_size=0.20, random_state=42, stratify=labels)
    show(f"Dataset images loaded: {data.shape[0]}\n")
    show(f"80% dataset for training : {trainImages.shape[0]}\n", clear=False)
    show(f"20% dataset for testing  : {testImages.shape[0]}", clear=False)


def calculateMetrics(algorithm, predict, testY):
    p = precision_score(testY, predict, average='macro', zero_division=0) * 100
    r = recall_score(testY, predict, average='macro', zero_division=0) * 100
    f = f1_score(testY, predict, average='macro', zero_division=0) * 100
    a = accuracy_score(testY, predict) * 100
    show(f"{algorithm} Accuracy  : {a:.2f}\n"
         f"{algorithm} Precision : {p:.2f}\n"
         f"{algorithm} Recall    : {r:.2f}\n"
         f"{algorithm} FMeasure  : {f:.2f}\n")
    metrics[algorithm] = {'Accuracy': a, 'Precision': p, 'Recall': r, 'F1 Score': f}
    conf_matrix = confusion_matrix(testY, predict, labels=range(len(CLASSES)))
    plt.figure(figsize=(5, 5))
    sns.heatmap(conf_matrix, xticklabels=CLASSES, yticklabels=CLASSES, annot=True, cmap="viridis", fmt="g")
    plt.title(f"{algorithm} Confusion matrix")
    plt.ylabel('True class')
    plt.xlabel('Predicted class')
    plt.show()


def save_history(hist, path):
    with open(path, 'wb') as f:
        pickle.dump(hist.history, f)


def RunYOLOV5():
    if not need(testImages, "Splitting Dataset"):
        return
    input_img = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = Conv2D(32, (3, 3), padding='same', activation='relu')(input_img)
    x = Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = MaxPooling2D((2, 2))(x)
    x = Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = MaxPooling2D((2, 2))(x)
    x = Flatten()(x)
    x = Dense(512, activation='relu')(x)
    x = Dense(512, activation='relu')(x)
    x_bb = Dense(12, name='bb')(x)                                         # 3 boxes x 4 coords
    x_class = Dense(len(CLASSES), activation='softmax', name='class')(x)   # damage class
    yolov5_model = Model([input_img], [x_bb, x_class])
    yolov5_model.compile(Adam(learning_rate=0.001), loss=['mse', 'categorical_crossentropy'],
                         metrics=['accuracy', 'accuracy'])
    if not os.path.exists("model/v5.hdf5"):
        checkpoint = ModelCheckpoint(filepath='model/v5.hdf5', verbose=1, save_best_only=True)
        hist = yolov5_model.fit(trainImages, [trainBBoxes, trainLabels], batch_size=32, epochs=20,
                                validation_split=0.2, callbacks=[checkpoint])
        save_history(hist, 'model/v5_history.pckl')
    else:
        yolov5_model.load_weights("model/v5.hdf5")
    predict = np.argmax(yolov5_model.predict(testImages)[1], axis=1)
    test = np.argmax(testLabels, axis=1)
    calculateMetrics("YoloV5", predict, test)


def RunYOLOV7():
    if not need(testImages, "Splitting Dataset"):
        return
    if not os.path.exists("model/v7.hdf5"):
        base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3)))
        flatten = Flatten()(base.output)
        bboxHead = Dense(16, activation="relu")(flatten)
        bboxHead = Dense(8, activation="relu")(bboxHead)
        bboxHead = Dense(8, activation="relu")(bboxHead)
        bboxHead = Dense(12, activation="sigmoid", name="bounding_box")(bboxHead)
        softmaxHead = Dense(16, activation="relu")(flatten)
        softmaxHead = Dropout(0.5)(softmaxHead)
        softmaxHead = Dense(8, activation="relu")(softmaxHead)
        softmaxHead = Dropout(0.5)(softmaxHead)
        softmaxHead = Dense(len(CLASSES), activation="softmax", name="class_label")(softmaxHead)
        yolov7_model = Model(inputs=base.input, outputs=(bboxHead, softmaxHead))
        yolov7_model.compile(loss={"class_label": "categorical_crossentropy", "bounding_box": "mean_squared_error"},
                             optimizer=Adam(learning_rate=1e-4),
                             metrics={"class_label": "accuracy", "bounding_box": "mse"})
        checkpoint = ModelCheckpoint(filepath='model/v7.hdf5', verbose=1, save_best_only=True)
        hist = yolov7_model.fit(trainImages, {"class_label": trainLabels, "bounding_box": trainBBoxes},
                                validation_data=(testImages, {"class_label": testLabels, "bounding_box": testBBoxes}),
                                batch_size=32, epochs=20, verbose=1, callbacks=[checkpoint])
        save_history(hist, 'model/v7.pckl')
    else:
        yolov7_model = load_model('model/v7.hdf5', compile=False)
    predict = np.argmax(yolov7_model.predict(testImages)[1], axis=1)
    test = np.argmax(testLabels, axis=1)
    calculateMetrics("YoloV7", predict, test)


def load_yolov8():
    global yolov8_model
    if yolov8_model is None and os.path.exists("model/best.pt"):
        yolov8_model = YOLO("model/best.pt")
    return yolov8_model


def RunYOLOV8():
    if not need(testImages, "Splitting Dataset"):
        return
    if not os.path.exists('model/v8_model.hdf5'):
        show("model/v8_model.hdf5 not found. Pull the model files with 'git lfs pull'.\n")
        return
    load_yolov8()
    predict = np.argmax(load_model('model/v8_model.hdf5', compile=False).predict(testImages)[1], axis=1)
    test = np.argmax(testLabels, axis=1)
    calculateMetrics("YoloV8", predict, test)


def comparisonGraph():
    if not metrics:
        show("Run at least one algorithm first.\n")
        return
    df = pd.DataFrame(metrics).T  # rows: algorithms, columns: metrics
    df.plot(kind='bar')
    plt.title("All Algorithms Performance Graph")
    plt.ylabel("Score (%)")
    plt.xticks(rotation=0)
    plt.show()


def damageDetection():
    filename = filedialog.askopenfilename(initialdir="testImages")
    if not filename:
        return
    model = load_yolov8()
    if model is None:
        show("Error: YOLOv8 model (best.pt) not found in model/ directory.\n")
        return
    frame = cv2.imread(filename)
    if frame is None:
        show(f"Could not read image: {filename}\n")
        return
    detections = model(frame)[0]
    damaged = 0
    for xmin, ymin, xmax, ymax, confidence, _cls in detections.boxes.data.tolist():
        if confidence >= CONFIDENCE:
            xmin, ymin, xmax, ymax = int(xmin), int(ymin), int(xmax), int(ymax)
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(frame, f"Road Damaged {confidence:.2f}", (xmin, max(ymin - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            damaged += 1
    if damaged == 0:
        cv2.putText(frame, "No Damage Detected", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
    show(f"{os.path.basename(filename)}: {damaged} damaged region(s) detected\n")
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    plt.show()


main = tkinter.Tk()
main.title("Automated Road Damage detection using UAV images and Deep Learning Techniques")
main.geometry("1200x1200")
main.config(bg='SlateBlue2')

title = Label(main, text='Automated Road Damage Detection Using UAV Images and Deep Learning Techniques',
              bg='SlateBlue4', fg='white', font=('times', 14, 'bold'), height=3, width=150)
title.place(x=0, y=5)

buttons = [
    ("Upload Dataset", UploadDataset),
    ("Preprocess Dataset", PreprocessDataset),
    ("Splitting Dataset", split),
    ("Run Existing YOLOV5 Algorithm", RunYOLOV5),
    ("Run Proposed YOLOV7 Algorithm", RunYOLOV7),
    ("Run Extension YOLOV8 Algorithm", RunYOLOV8),
    ("Run Comparison Graph", comparisonGraph),
    ("Upload Test Images", damageDetection),
]
for i, (label, command) in enumerate(buttons):
    Button(main, text=label, command=command, font=('times', 13, 'bold')).place(x=50, y=100 + i * 47)

text = Text(main, height=30, width=118, font=('times', 12, 'bold'))
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=330, y=100)

if __name__ == "__main__":
    main.mainloop()
