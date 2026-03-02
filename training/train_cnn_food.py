import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

def load_dataset(data_dir, batch_size=32, img_size=(224, 224)):
    """Load dataset from a single `images` directory and automatically split.

    `data_dir` should point to `.../food-101` where an `images/` folder exists
    containing one sub-folder per class. We create an 80/20 train/val split
    on the fly using Keras' `validation_split` argument so there is NO need
    for explicit `train/` and `val/` directories.
    """

    images_root = os.path.join(data_dir, 'images')
    if not os.path.isdir(images_root):
        raise ValueError(f"Expected images directory at {images_root}.")

    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        images_root,
        seed=42,
        validation_split=0.2,
        subset='training',
        image_size=img_size,
        batch_size=batch_size,
        label_mode='categorical'
    )

    class_names = train_ds.class_names  # preserve before prefetch wraps

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        images_root,
        seed=42,
        validation_split=0.2,
        subset='validation',
        image_size=img_size,
        batch_size=batch_size,
        label_mode='categorical'
    )
    
    # Apply data augmentation to training set
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.1),
    ])
    
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Optimize data loading
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    
    return train_ds, val_ds, class_names

def build_model(num_classes):
    """Build EfficientNet model with fine-tuning of last 2 blocks."""
    # Load base model
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )
    
    # Freeze all layers except the last 2 blocks
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=outputs)
    
    # Compile model with label smoothing
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
    )
    
    return model

def main():
    parser = argparse.ArgumentParser(description='Train CNN for food recognition')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='models', help='Output directory for saved models')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--resume', type=str, help='Path to an existing .h5/.keras model to resume training from')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    train_ds, val_ds, class_names = load_dataset(args.data_dir, args.batch_size)
    num_classes = len(class_names)
    print(f"Number of food classes: {num_classes}")
    
    # Build or load model
    initial_epoch = 0
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming training from {args.resume}")
        model = tf.keras.models.load_model(args.resume)
        # Optional: set initial_epoch based on previous training (if you stored it)
        initial_epoch = 0
    else:
        model = build_model(num_classes)
    
    # Define callbacks
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(args.output_dir, 'efficientnet_food_recognition.h5'),
            monitor='val_accuracy',
            save_best_only=True
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=5,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6
        )
    ]
    
    # Train model
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=initial_epoch,
        epochs=args.epochs + initial_epoch,
        callbacks=callbacks
    )
    
    # Save the final model
    model.save(os.path.join(args.output_dir, 'efficientnet_food_recognition_final.h5'))
    print(f"Model saved to {os.path.join(args.output_dir, 'efficientnet_food_recognition_final.h5')}")

if __name__ == '__main__':
    main()
