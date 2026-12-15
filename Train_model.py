import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. الإعدادات الأساسية
DATA_DIR = r"C:\Users\East-Sound\OneDrive\Desktop\Data vis"
IMG_SIZE = (128, 128)  # حجم خفيف وسريع للتدريب على CPU
BATCH_SIZE = 32
EPOCHS = 3  # كافية جداً مع Transfer Learning للوصول لدقة عالية

# 2. تحميل بيانات التدريب والاختبار
train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False  # مهم جداً لعدم خلط التسميات عند حساب مصفوفة الارتباك
)

class_names = train_ds.class_names  # ['Negative', 'Positive']
print("Detected classes:", class_names)

# تحسين سرعة قراءة البيانات
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# 3. بناء الموديل باستخدام MobileNetV2
base_model = MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # تجميد الأوزان الأساسية لتسريع التدريب

inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 4. بدء التدريب
print("Model has been built and compiled. Starting training...\n")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# 5. حفظ الموديل المدرب
model.save("crack_classifier.keras")
print("\n Model saved as : crack_classifier.keras")

# 6. استخراج التوقعات على بيانات الاختبار لحفظها لداشبورد Plotly
print("loading predictions for evaluation... \n")
y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0).flatten().tolist()
y_probs = model.predict(val_ds).flatten().tolist()

eval_data = {
    "class_names": class_names,
    "y_true": y_true,
    "y_probs": y_probs,
    "history": {
        "accuracy": [float(v) for v in history.history["accuracy"]],
        "val_accuracy": [float(v) for v in history.history["val_accuracy"]],
        "loss": [float(v) for v in history.history["loss"]],
        "val_loss": [float(v) for v in history.history["val_loss"]]
    }
}

with open("eval_results.json", "w", encoding="utf-8") as f:
    json.dump(eval_data, f)

print("result data have been saved to : eval_results.json")