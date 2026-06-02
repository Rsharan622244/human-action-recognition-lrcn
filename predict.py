import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    TimeDistributed,
    Conv2D,
    MaxPooling2D,
    Dropout,
    GlobalAveragePooling2D,
    LSTM,
    Dense
)

CLASSES_LIST = ["PullUps", "TaiChi", "Skijet", "Billiards"]

SEQUENCE_LENGTH = 20
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 64

def predict_video(video_path):
    frames = []

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_frames_window = max(total_frames // SEQUENCE_LENGTH, 1)

    for i in range(SEQUENCE_LENGTH):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * skip_frames_window)

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
        frame = frame / 255.0

        frames.append(frame)

    cap.release()

    while len(frames) < SEQUENCE_LENGTH:
        frames.append(np.zeros((64, 64, 3)))

    frames = np.array(frames)

    prediction = model.predict(
        np.expand_dims(frames, axis=0),
        verbose=0
    )[0]

    predicted_class = CLASSES_LIST[np.argmax(prediction)]

    return predicted_class, prediction

def create_LRCN_model():

    model = Sequential()

    model.add(
        TimeDistributed(
            Conv2D(16, (3,3), padding='same', activation='relu'),
            input_shape=(20,64,64,3)
        )
    )

    model.add(TimeDistributed(MaxPooling2D((4,4))))
    model.add(TimeDistributed(Dropout(0.25)))

    model.add(
        TimeDistributed(
            Conv2D(32,(3,3),padding='same',activation='relu')
        )
    )

    model.add(TimeDistributed(MaxPooling2D((4,4))))
    model.add(TimeDistributed(Dropout(0.25)))

    model.add(
        TimeDistributed(
            Conv2D(64,(3,3),padding='same',activation='relu')
        )
    )

    model.add(TimeDistributed(MaxPooling2D((2,2))))
    model.add(TimeDistributed(Dropout(0.25)))

    model.add(
        TimeDistributed(
            Conv2D(64,(3,3),padding='same',activation='relu')
        )
    )

    model.add(TimeDistributed(MaxPooling2D((2,2))))

    model.add(TimeDistributed(GlobalAveragePooling2D()))

    model.add(LSTM(32))

    model.add(Dropout(0.5))

    model.add(Dense(4, activation='softmax'))

    return model


model = create_LRCN_model()

model.load_weights("LRCN_model_4class_87acc.h5")