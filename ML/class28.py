import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

np.random.seed(42)
tf.random.set_seed(42)

(x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train_full = x_train_full.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

y_train_full_cat = to_categorical(y_train_full, 10)

x_train = x_train_full[:25000]
y_train = y_train_full_cat[:25000]

x_val = x_train_full[25000:30000]
y_val = y_train_full_cat[25000:30000]

print(f"Train: {x_train.shape}, Val: {x_val.shape}, Test: {x_test.shape}")
#величины частично из 2 дз, но хз, тут значения дропаутов не так сильно влияют,
#увеличение до 0.45 не особо заметно изменило точность, наверное, оптимально
model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    
    layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.0002)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.0002)),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=16,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    x_train, y_train,
    epochs=30,
    batch_size=64,
    validation_data=(x_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'], label='train', linewidth=2)
axes[0].plot(history.history['val_loss'], label='val', linewidth=2)
axes[0].set_title('Loss')
axes[0].set_xlabel('Эпоха')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['accuracy'], label='train', linewidth=2)
axes[1].plot(history.history['val_accuracy'], label='val', linewidth=2)
axes[1].set_title('Accuracy')
axes[1].set_xlabel('Эпоха')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("\nОценка на тестовой выборке:")

y_pred_proba = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
rec  = recall_score(y_test, y_pred, average='macro')
f1   = f1_score(y_test, y_pred, average='macro')

print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 macro:  {f1:.4f}")

print("\nДетальный отчёт по классам:")
print(classification_report(y_test, y_pred, digits=4))

plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix(какие-то клеточки, хз) – Оптимизированная модель')
plt.xlabel('Предсказано')
plt.ylabel('Истина')
plt.show()

input()
