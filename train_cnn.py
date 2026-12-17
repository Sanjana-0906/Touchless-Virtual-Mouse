import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# ==========================================================
# SETTINGS
# ==========================================================

IMG_SIZE = 128

REAL_PATH = "first_dataset/real"

PRINTED_PATH = "first_dataset/spoof/printed"

REPLAY_PATH = "first_dataset/spoof/replay"

MODEL_PATH = "models/spoof_model.keras"

EPOCHS = 50

BATCH_SIZE = 32

# ==========================================================
# LOAD IMAGES
# ==========================================================

images = []
labels = []

def load_folder(folder, label):

    count = 0

    for root, dirs, files in os.walk(folder):

        for file in files:

            if file.lower().endswith((".jpg",".jpeg",".png")):

                path = os.path.join(root,file)

                img = cv2.imread(path)

                if img is None:
                    continue

                img = cv2.cvtColor(
                    img,
                    cv2.COLOR_BGR2RGB
                )

                img = cv2.resize(
                    img,
                    (IMG_SIZE,IMG_SIZE)
                )

                images.append(img)

                labels.append(label)

                count += 1

    return count


print("\nLoading REAL images...")
real_count = load_folder(
    REAL_PATH,
    0
)

print("Loading PRINTED images...")
printed_count = load_folder(
    PRINTED_PATH,
    1
)

print("Loading REPLAY images...")
replay_count = load_folder(
    REPLAY_PATH,
    1
)

print("\nDataset Summary")
print("------------------------")
print("Real      :",real_count)
print("Printed   :",printed_count)
print("Replay    :",replay_count)
print("------------------------")
print("Total     :",len(images))

images = np.array(
    images,
    dtype=np.float32
)

labels = np.array(labels)

images = images / 255.0

# ==========================================================
# TRAIN / TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("\nTraining :",len(X_train))
print("Validation :",len(X_val))
print("Testing :",len(X_test))

y_train = to_categorical(y_train,2)

y_val = to_categorical(y_val,2)

y_test = to_categorical(y_test,2)

# ==========================================================
# DATA AUGMENTATION
# ==========================================================

train_datagen = ImageDataGenerator(

    rotation_range=20,

    zoom_range=0.20,

    width_shift_range=0.20,

    height_shift_range=0.20,

    shear_range=0.15,

    horizontal_flip=True,

    fill_mode='nearest'
)

train_generator = train_datagen.flow(

    X_train,

    y_train,

    batch_size=BATCH_SIZE
)

print("\nDataset Ready...")
# ==========================================================
# CNN MODEL
# ==========================================================

model = Sequential([

    Conv2D(
        32,
        (3,3),
        activation='relu',
        padding='same',
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    BatchNormalization(),

    MaxPooling2D((2,2)),


    Conv2D(
        64,
        (3,3),
        activation='relu',
        padding='same'
    ),

    BatchNormalization(),

    MaxPooling2D((2,2)),


    Conv2D(
        128,
        (3,3),
        activation='relu',
        padding='same'
    ),

    BatchNormalization(),

    MaxPooling2D((2,2)),


    Conv2D(
        256,
        (3,3),
        activation='relu',
        padding='same'
    ),

    BatchNormalization(),

    MaxPooling2D((2,2)),


    Flatten(),


    Dense(
        512,
        activation='relu'
    ),

    Dropout(0.50),


    Dense(
        128,
        activation='relu'
    ),

    Dropout(0.30),


    Dense(
        2,
        activation='softmax'
    )

])

# ==========================================================
# MODEL SUMMARY
# ==========================================================

model.summary()

# ==========================================================
# COMPILE MODEL
# ==========================================================

optimizer = Adam(
    learning_rate=0.0001
)

model.compile(

    optimizer=optimizer,

    loss='categorical_crossentropy',

    metrics=['accuracy']
)

# ==========================================================
# CALLBACKS
# ==========================================================

os.makedirs("models", exist_ok=True)

early_stop = EarlyStopping(

    monitor='val_loss',

    patience=8,

    restore_best_weights=True,

    verbose=1
)

checkpoint = ModelCheckpoint(

    MODEL_PATH,

    monitor='val_accuracy',

    save_best_only=True,

    verbose=1
)

reduce_lr = ReduceLROnPlateau(

    monitor='val_loss',

    factor=0.2,

    patience=4,

    verbose=1,

    min_lr=1e-6
)

callbacks = [

    early_stop,

    checkpoint,

    reduce_lr

]

# ==========================================================
# START TRAINING
# ==========================================================

print("\nTraining Started...\n")

history = model.fit(

    train_generator,

    epochs=EPOCHS,

    validation_data=(

        X_val,

        y_val

    ),

    callbacks=callbacks,

    verbose=1
)

print("\nTraining Completed Successfully.")