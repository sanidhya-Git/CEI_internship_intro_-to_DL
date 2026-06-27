import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

print("TensorFlow version:", tf.__version__)

(train_images, train_labels), (test_images, test_labels) = \
    tf.keras.datasets.cifar10.load_data()

CATEGORY_NAMES = [
    'Airplane', 'Automobile', 'Bird',  'Cat',  'Deer',
    'Dog',      'Frog',       'Horse', 'Ship', 'Truck'
]

print(f"Training set  → images: {train_images.shape}, labels: {train_labels.shape}")
print(f"Test set      → images: {test_images.shape},  labels: {test_labels.shape}")
print(f"Pixel range before normalisation: {train_images.min()} – {train_images.max()}")


def display_sample_grid(images, labels, category_list, num_cols=5, num_rows=4):
    total = num_cols * num_rows
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 8))
    fig.suptitle("Random CIFAR-10 Training Samples", fontsize=14, fontweight='bold')
    indices = np.random.choice(len(images), total, replace=False)
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(images[idx])
        ax.set_title(category_list[labels[idx][0]], fontsize=8)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

display_sample_grid(train_images, train_labels, CATEGORY_NAMES)

train_scaled = train_images.astype("float32") / 255.0
test_scaled  = test_images.astype("float32")  / 255.0

train_flat = train_scaled.reshape(len(train_scaled), -1)
test_flat  = test_scaled.reshape(len(test_scaled),  -1)

print(f"\nANN input shape : {train_flat.shape}")
print(f"CNN input shape : {train_scaled.shape}")


def plot_training_curves(history_obj, model_label):
    acc      = history_obj.history['accuracy']
    val_acc  = history_obj.history['val_accuracy']
    loss     = history_obj.history['loss']
    val_loss = history_obj.history['val_loss']
    epoch_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{model_label} – Training Curves", fontsize=13, fontweight='bold')

    ax1.plot(epoch_range, acc,     label='Train Acc',  color='royalblue')
    ax1.plot(epoch_range, val_acc, label='Val Acc',    color='darkorange', linestyle='--')
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy")
    ax1.set_title("Accuracy over Epochs"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epoch_range, loss,     label='Train Loss', color='royalblue')
    ax2.plot(epoch_range, val_loss, label='Val Loss',   color='darkorange', linestyle='--')
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Loss")
    ax2.set_title("Loss over Epochs"); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


ann_model = models.Sequential([
    layers.Dense(1024, activation='relu', input_shape=(3072,)),
    layers.Dropout(0.3),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dense(10,  activation='softmax')
], name="Improved_ANN")

ann_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

ann_model.summary()

early_stop_ann = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

ann_history = ann_model.fit(
    train_flat, train_labels,
    epochs=20,
    batch_size=128,
    validation_split=0.1,
    callbacks=[early_stop_ann],
    verbose=1
)

ann_loss, ann_accuracy = ann_model.evaluate(test_flat, test_labels, verbose=0)
print(f"\nANN  →  Test Loss: {ann_loss:.4f}  |  Test Accuracy: {ann_accuracy:.4f}")

plot_training_curves(ann_history, "Improved ANN")


cnn_model = models.Sequential([
    layers.Conv2D(32, kernel_size=(3, 3), padding='same',
                  activation='relu', input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, kernel_size=(3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, kernel_size=(3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.Conv2D(64, kernel_size=(3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, kernel_size=(3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
], name="Deep_CNN")

cnn_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

cnn_model.summary()

early_stop_cnn = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1,
    min_lr=1e-6
)

cnn_history = cnn_model.fit(
    train_scaled, train_labels,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop_cnn, reduce_lr],
    verbose=1
)

cnn_loss, cnn_accuracy = cnn_model.evaluate(test_scaled, test_labels, verbose=0)
print(f"\nCNN  →  Test Loss: {cnn_loss:.4f}  |  Test Accuracy: {cnn_accuracy:.4f}")

plot_training_curves(cnn_history, "Deep CNN")


augmentation_pipeline = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
], name="Augmentation_Pipeline")

augmented_cnn = models.Sequential([
    augmentation_pipeline,

    layers.Conv2D(32, (3, 3), padding='same', activation='relu',
                  input_shape=(32, 32, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
], name="Augmented_CNN")

augmented_cnn.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

augmented_cnn.summary()

early_stop_aug = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=6,
    restore_best_weights=True,
    verbose=1
)

reduce_lr_aug = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    verbose=1,
    min_lr=1e-6
)

aug_history = augmented_cnn.fit(
    train_scaled, train_labels,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop_aug, reduce_lr_aug],
    verbose=1
)

aug_loss, aug_accuracy = augmented_cnn.evaluate(test_scaled, test_labels, verbose=0)
print(f"\nAugmented CNN  →  Test Loss: {aug_loss:.4f}  |  Test Accuracy: {aug_accuracy:.4f}")

plot_training_curves(aug_history, "Augmented CNN")


def overlay_val_accuracy(histories, model_names, colors=None):
    if colors is None:
        colors = ['steelblue', 'tomato', 'seagreen', 'goldenrod']
    plt.figure(figsize=(10, 5))
    for hist, name, color in zip(histories, model_names, colors):
        val_acc = hist.history['val_accuracy']
        plt.plot(range(1, len(val_acc) + 1), val_acc,
                 label=name, color=color, linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Validation Accuracy", fontsize=12)
    plt.title("Validation Accuracy Comparison Across Models", fontsize=13, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

overlay_val_accuracy(
    [ann_history, cnn_history, aug_history],
    ["Improved ANN", "Deep CNN", "Augmented CNN"]
)


summary_df = pd.DataFrame({
    "Model": ["Improved ANN", "Deep CNN", "Augmented CNN"],
    "Architecture": [
        "Dense(1024→512→256→128) + Dropout",
        "Conv(32→64→128) + BN + Dropout",
        "Augment + Conv(32→64→128) + BN + Dropout"
    ],
    "Test Loss":     [round(ann_loss, 4),  round(cnn_loss, 4),  round(aug_loss, 4)],
    "Test Accuracy": [round(ann_accuracy, 4), round(cnn_accuracy, 4), round(aug_accuracy, 4)],
    "Epochs Trained": [
        len(ann_history.history['accuracy']),
        len(cnn_history.history['accuracy']),
        len(aug_history.history['accuracy'])
    ]
})

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)
print(summary_df.to_string(index=False))
print("=" * 70)

best_idx   = summary_df["Test Accuracy"].idxmax()
best_model = summary_df.loc[best_idx, "Model"]
best_acc   = summary_df.loc[best_idx, "Test Accuracy"]
print(f"\nBest performer: {best_model}  ({best_acc * 100:.2f}% accuracy)")


raw_predictions   = augmented_cnn.predict(test_scaled, verbose=0)
predicted_classes = np.argmax(raw_predictions, axis=1)
true_classes      = test_labels.flatten()

per_class_accuracy = {}
for class_idx, class_name in enumerate(CATEGORY_NAMES):
    mask = (true_classes == class_idx)
    correct = np.sum(predicted_classes[mask] == true_classes[mask])
    per_class_accuracy[class_name] = correct / mask.sum()

class_acc_series = pd.Series(per_class_accuracy).sort_values()

plt.figure(figsize=(10, 5))
bars = plt.barh(class_acc_series.index, class_acc_series.values,
                color=plt.cm.RdYlGn(class_acc_series.values))
plt.xlabel("Accuracy", fontsize=12)
plt.title("Augmented CNN – Per-Class Test Accuracy", fontsize=13, fontweight='bold')
for bar, val in zip(bars, class_acc_series.values):
    plt.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
             f"{val:.2%}", va='center', fontsize=9)
plt.xlim(0, 1.05)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

print("\nPer-class accuracy (Augmented CNN):")
for name, acc in class_acc_series.items():
    print(f"  {name:<12}: {acc:.2%}")


def show_predictions(images, true_cls, pred_cls, category_list,
                     correct=True, num_show=10):
    mask = (true_cls == pred_cls) if correct else (true_cls != pred_cls)
    chosen = np.where(mask)[0][:num_show]
    title_prefix = "Correct" if correct else "Incorrect"
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle(f"{title_prefix} Predictions – Augmented CNN",
                 fontsize=13, fontweight='bold')
    for ax, idx in zip(axes.flat, chosen):
        ax.imshow(images[idx])
        t_lbl = category_list[true_cls[idx]]
        p_lbl = category_list[pred_cls[idx]]
        colour = 'green' if correct else 'red'
        ax.set_title(f"T: {t_lbl}\nP: {p_lbl}", fontsize=8, color=colour)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

show_predictions(test_scaled, true_classes, predicted_classes, CATEGORY_NAMES, correct=True)
show_predictions(test_scaled, true_classes, predicted_classes, CATEGORY_NAMES, correct=False)

print("\nAll models trained and evaluated successfully.")
print(f"Best overall accuracy: {best_acc * 100:.2f}% ({best_model})")
