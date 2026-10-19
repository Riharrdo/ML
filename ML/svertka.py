import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

np.random.seed(42)
tf.random.set_seed(42)

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

class_names = ['Футболка', 'Брюки', 'Свитер', 'Платье', 'Пальто', 
               'Сандалии', 'Рубашка', 'Кроссовки', 'Сумка', 'Ботинки']

x_train = x_train / 255.0
x_test = x_test / 255.0

x_train = x_train[..., None]
x_test = x_test[..., None]

print('Обучающая выборка: ', x_train.shape)
print('Тестовая выборка: ', x_test.shape)

from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    
    layers.Dense(10, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x_train, y_train, 
    epochs=20,
    validation_split=0.1, 
    batch_size=64,
    verbose=1
)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='обучение')
plt.plot(history.history['val_accuracy'], label='валидация')
plt.xlabel('Эпоха'); plt.ylabel('Точность')
plt.legend(); plt.title('Точность')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='обучение')
plt.plot(history.history['val_loss'], label='валидация')
plt.xlabel('Эпоха'); plt.ylabel('Потери')
plt.legend(); plt.title('Потери')

plt.tight_layout()
plt.show()

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f'\nТочность на тестовой выборке: {test_acc:.4f}')

print("\nРасчет метрик...")
probs = model.predict(x_test, verbose=0)
preds = np.argmax(probs, axis=1)

acc  = accuracy_score(y_test, preds)
prec = precision_score(y_test, preds, average='macro')
rec  = recall_score(y_test, preds, average='macro')
f1   = f1_score(y_test, preds, average='macro')

print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 macro:  {f1:.4f}")

print("\nДетальный отчет по классам:")
print(classification_report(y_test, preds, target_names=class_names))

plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names, cbar=False)
plt.title('Confusion Matrix – Fashion MNIST')
plt.xlabel('Предсказано')
plt.ylabel('Истина')
plt.xticks(rotation=45)
plt.show()

probs_10 = model.predict(x_test[:10],verbose=0)
preds_10 = np.argmax(probs_10, axis=1)
confs_10 = np.max(probs_10, axis=1)

plt.figure(figsize=(14, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap='gray')
    true_label = class_names[y_test[i]]
    pred_label = class_names[preds_10[i]]
    color = 'green' if preds_10[i] == y_test[i] else 'red'
    plt.title(f'Ист: {true_label}\nПред: {pred_label}\n({confs_10[i]*100:.1f}%)', color=color)
    plt.axis('off')
plt.tight_layout()
plt.show()
input()
