import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    TimeDistributed, LSTM, Dense, Dropout
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =================================================
# LOAD DATA
# =================================================
X_train = np.load("data/npy_dataset/X_train.npy")
y_train = np.load("data/npy_dataset/y_train.npy")

X_val = np.load("data/npy_dataset/X_val.npy")
y_val = np.load("data/npy_dataset/y_val.npy")

print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)

SEQ_LEN = X_train.shape[1]
IMG_SHAPE = (112, 112, 3)

# =================================================
# BUILD CNN–LSTM MODEL (REGULARIZED)
# =================================================
model = Sequential()

# -------- CNN FEATURE EXTRACTION --------
model.add(TimeDistributed(
    Conv2D(16, (3, 3), activation="relu"),
    input_shape=(SEQ_LEN, *IMG_SHAPE)
))
model.add(TimeDistributed(MaxPooling2D((2, 2))))

model.add(TimeDistributed(
    Conv2D(32, (3, 3), activation="relu")
))
model.add(TimeDistributed(MaxPooling2D((2, 2))))

model.add(TimeDistributed(Flatten()))

# -------- TEMPORAL LEARNING --------
model.add(LSTM(64))
model.add(Dropout(0.5))

# -------- CLASSIFIER --------
model.add(Dense(32, activation="relu"))
model.add(Dropout(0.5))
model.add(Dense(1, activation="sigmoid"))

model.summary()

# =================================================
# COMPILE MODEL (KEY FIXES)
# =================================================
loss_fn = tf.keras.losses.BinaryCrossentropy(
    label_smoothing=0.1   # reduces overconfidence
)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss=loss_fn,
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

# =================================================
# CALLBACKS
# =================================================
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "models/cnn_lstm_fall_detection.h5",
        monitor="val_loss",
        save_best_only=True
    )
]

# =================================================
# TRAIN MODEL
# =================================================
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=4,
    callbacks=callbacks
)

print("[INFO] Training completed successfully.")
print("[INFO] Best model saved to models/cnn_lstm_fall_detection.h5")
