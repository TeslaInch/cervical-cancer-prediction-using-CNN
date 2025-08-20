# =========================================
# 1. Import Libraries
# =========================================
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# =========================================
# 2. Dataset Path
# =========================================
DATASET_PATH = "/kaggle/input/cervical-cancer-largest-dataset-sipakmed/SIPaKMeD"

# =========================================
# 3. Preprocess Images
# =========================================
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # 80% train, 20% val
)

train_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(64,64),    # smaller images = faster training
    batch_size=16,          # smaller batch size = less memory
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_gen = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(64,64),
    batch_size=16,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

num_classes = len(train_gen.class_indices)
print("Class labels:", train_gen.class_indices)

# =========================================
# 4. Build CNN Model (lightweight)
# =========================================
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation="relu", input_shape=(64,64,3)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# =========================================
# 5. Train on ONLY 20% of the dataset
# =========================================
steps_per_epoch = int(0.2 * len(train_gen))   # only use 20% of training batches
validation_steps = int(0.2 * len(val_gen))    # only use 20% of validation batches

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5,                      # fewer epochs for speed
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps
)

# =========================================
# 6. Evaluate Model
# =========================================
y_true = val_gen.classes
y_pred = np.argmax(model.predict(val_gen), axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=val_gen.class_indices.keys()))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# =========================================
# 7. Plot Accuracy & Loss
# =========================================
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label="Train Acc")
plt.plot(history.history['val_accuracy'], label="Val Acc")
plt.legend()
plt.title("Model Accuracy")

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Val Loss")
plt.legend()
plt.title("Model Loss")

plt.show()

# =========================================
# 8. Save Trained Model
# =========================================
model.save("/kaggle/working/cervical_cnn_light.h5")
print("Model saved as cervical_cnn_light.h5")
