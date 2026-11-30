"""
WAiNK · обучение классификатора марок/моделей (Stanford Cars, 196 классов) + экспорт в TensorFlow.js.

    pip install -r training/requirements.txt
    python training/train.py

Результат: ../model/model.json, group1-shard*.bin, labels.json -> просто закоммить в репозиторий.
Датасет: https://huggingface.co/datasets/tanganke/stanford_cars (8144 train / 8041 test).
"""
import json
import os

import numpy as np
import tensorflow as tf
from datasets import load_dataset

IMG, BATCH = 224, 32
EPOCHS_HEAD, EPOCHS_FT = 6, 14
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "model")
SAVED = os.path.join(ROOT, "saved_model")

ds = {
    "train": load_dataset("tanganke/stanford_cars", split="train"),
    "test": load_dataset("tanganke/stanford_cars", split="test"),
}
names = ds["train"].features["label"].names
n_classes = len(names)
print("Классов:", n_classes)


def gen(split):
    for ex in ds[split]:
        img = ex["image"].convert("RGB").resize((IMG, IMG))
        yield np.asarray(img, dtype=np.float32), np.int32(ex["label"])


aug = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.06),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomTranslation(0.06, 0.06),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomBrightness(0.10),
    ],
    name="aug",
)

def make_ds(split, training):
    d = tf.data.Dataset.from_generator(
        lambda s=split: gen(s),
        output_signature=(tf.TensorSpec((IMG, IMG, 3), tf.float32), tf.TensorSpec((), tf.int32)),
    )
    if training:
        d = d.shuffle(2048)    
        d = d.map(lambda img, lab: (aug(img), lab), num_parallel_calls=tf.data.AUTOTUNE)
    return d.batch(BATCH).prefetch(tf.data.AUTOTUNE)


train, val = make_ds("train", True), make_ds("test", False)


# EfficientNetB0 сам нормализует вход 0..255 — в браузере подаём сырые пиксели.
base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3), pooling="avg"
)
base.trainable = False
inp = tf.keras.Input((IMG, IMG, 3))
x = base(x, training=False)
x = tf.keras.layers.Dropout(0.3)(x)
out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
model = tf.keras.Model(inp, out)

cb = [
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_accuracy", factor=0.3, patience=2),
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
]

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=EPOCHS_HEAD, callbacks=cb)

base.trainable = True
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=EPOCHS_FT, callbacks=cb)

print("Val accuracy:", model.evaluate(val))

try:
    model.export(SAVED)            # Keras 3 / TF >= 2.16
except AttributeError:
    tf.saved_model.save(model, SAVED)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "labels.json"), "w", encoding="utf-8") as f:
    json.dump(names, f, ensure_ascii=False)

import sys
from unittest.mock import MagicMock
sys.modules.setdefault('tensorflow_decision_forests', MagicMock())
from tensorflowjs.converters import tf_saved_model_conversion_v2
tf_saved_model_conversion_v2.convert_tf_saved_model(
    SAVED, OUT,
    signature_def='serving_default',
    saved_model_tags='serve',
    control_flow_v2=True,
    quantization_dtype_map={'uint8': '*'})
print("Готово. Закоммить папку model/ — сайт перейдёт из DEMO в NEURAL.")
