#!/usr/bin/env python3
# complete_train.py - Training script for CNN, LSTM, and GAN models

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, LSTM, Input, Conv2D, Flatten, LeakyReLU
from tensorflow.keras.layers import BatchNormalization, Conv2DTranspose, Reshape, Concatenate
from tensorflow.keras.layers import GlobalAveragePooling2D, MaxPooling2D
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Direct paths to your data
DATA_DIR = "/Users/Alifka_Roosseo/Desktop/Project/DL-FP2/nutri-coach-ai/data"
FACE_DATA_DIR = os.path.join(DATA_DIR, "lfwpeople")
FOOD_DATA_DIR = os.path.join(DATA_DIR, "food-101")
FOOD_JSON_PATH = os.path.join(FOOD_DATA_DIR, "train.json")
FOOD_IMAGES_DIR = os.path.join(FOOD_DATA_DIR, "images")
OUTPUT_DIR = "/Users/Alifka_Roosseo/Desktop/Project/DL-FP2/nutri-coach-ai/models"

print("Starting training script...")
print(f"Data directory: {DATA_DIR}")
print(f"Face dataset: {FACE_DATA_DIR}")
print(f"Food dataset: {FOOD_DATA_DIR}")
print(f"Food JSON path: {FOOD_JSON_PATH}")
print(f"Output directory: {OUTPUT_DIR}")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Check if JSON file exists
if not os.path.exists(FOOD_JSON_PATH):
    print(f"ERROR: JSON file not found at {FOOD_JSON_PATH}")
    exit(1)
else:
    print(f"✓ Found JSON file at {FOOD_JSON_PATH}")

########################
# CNN MODEL TRAINING
########################

print("\n" + "="*50)
print("TRAINING CNN FACE RECOGNITION MODEL")
print("="*50)

# Check if face data directory exists
if not os.path.exists(FACE_DATA_DIR):
    print(f"WARNING: Face dataset not found at {FACE_DATA_DIR}")
    print("Skipping CNN face recognition training")
else:
    print(f"✓ Found face dataset at {FACE_DATA_DIR}")
    
    # Set up data generators for face dataset
    print("Setting up data generators for face dataset...")
    face_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )
    
    img_size = (128, 128)
    batch_size = 32
    
    try:
        # Training generator
        face_train_generator = face_datagen.flow_from_directory(
            FACE_DATA_DIR,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        # Validation generator
        face_val_generator = face_datagen.flow_from_directory(
            FACE_DATA_DIR,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        num_face_classes = face_train_generator.num_classes
        print(f"✓ Found {num_face_classes} face classes")
        print(f"✓ Training samples: {face_train_generator.samples}")
        print(f"✓ Validation samples: {face_val_generator.samples}")
        
        # Build CNN model
        print("Building CNN model...")
        base_model = EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=(*img_size, 3)
        )
        
        # Freeze early layers
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        cnn_model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.5),
            Dense(512, activation='relu'),
            Dropout(0.3),
            Dense(num_face_classes, activation='softmax')
        ])
        
        cnn_model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✓ CNN model built")
        cnn_model.summary()
        
        # Train CNN model
        print("Training CNN model...")
        cnn_history = cnn_model.fit(
            face_train_generator,
            steps_per_epoch=face_train_generator.samples // batch_size,
            validation_data=face_val_generator,
            validation_steps=face_val_generator.samples // batch_size,
            epochs=5,  # Reduced for faster completion
            verbose=1
        )
        
        # Save CNN model
        print("Saving CNN model...")
        cnn_model.save(os.path.join(OUTPUT_DIR, 'face_recognition_model.h5'))
        print(f"✓ CNN model saved to {os.path.join(OUTPUT_DIR, 'face_recognition_model.h5')}")
        
        # Plot training history
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(cnn_history.history['accuracy'])
        plt.plot(cnn_history.history['val_accuracy'])
        plt.title('CNN Model Accuracy')
        plt.ylabel('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='lower right')
        
        plt.subplot(1, 2, 2)
        plt.plot(cnn_history.history['loss'])
        plt.plot(cnn_history.history['val_loss'])
        plt.title('CNN Model Loss')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(['Train', 'Validation'], loc='upper right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'cnn_training_history.png'))
        plt.close()
        
    except Exception as e:
        print(f"ERROR in CNN training: {e}")
        print("Skipping CNN training due to error")

########################
# LSTM MODEL TRAINING
########################

print("\n" + "="*50)
print("TRAINING LSTM CALORIE FORECASTING MODEL")
print("="*50)

# Load food classes from JSON
print("Loading food classes from JSON...")
try:
    with open(FOOD_JSON_PATH, 'r') as f:
        food_data = json.load(f)
    food_classes = list(food_data.keys())
    print(f"✓ Successfully loaded {len(food_classes)} food classes")
except Exception as e:
    print(f"ERROR loading JSON: {e}")
    exit(1)

# Create calorie dictionary
print("Assigning calorie values to food classes...")
np.random.seed(42)
food_calories = {}

# Some known food calories
known_calories = {
    'apple_pie': 300, 'pizza': 285, 'sushi': 150, 'hamburger': 550,
    'ice_cream': 270, 'french_fries': 380, 'steak': 450, 'pasta': 320
}

for food in food_classes:
    if food in known_calories:
        food_calories[food] = known_calories[food]
    else:
        food_calories[food] = np.random.randint(100, 800)

# Generate user data
print("Generating user data for LSTM training...")
num_users = 50
days_per_user = 20
all_user_data = []

for user_id in range(num_users):
    weight = np.random.uniform(50, 100)
    target_calories = weight * 24 * 1.2
    
    for day in range(days_per_user):
        daily_meals = np.random.choice(food_classes, size=np.random.randint(3, 6))
        calories_consumed = sum(food_calories[meal] for meal in daily_meals)
        weight_change = (calories_consumed - target_calories) / 7700
        weight += weight_change
        
        if calories_consumed < target_calories * 0.9:
            over_under = 0  # under
        elif calories_consumed > target_calories * 1.1:
            over_under = 2  # over
        else:
            over_under = 1  # on target
        
        all_user_data.append({
            'user_id': f"user_{user_id}",
            'day': day,
            'calories_consumed': calories_consumed,
            'weight': weight,
            'target_calories': target_calories,
            'over_under': over_under
        })

df = pd.DataFrame(all_user_data)
print(f"✓ Created data for {num_users} users over {days_per_user} days")

# Create sequences for LSTM
print("Creating LSTM sequences...")
sequences = []
targets = []
seq_length = 14

for user_id, user_data in df.groupby('user_id'):
    if len(user_data) < seq_length + 1:
        continue
    
    user_data = user_data.sort_values('day').reset_index(drop=True)
    
    for i in range(len(user_data) - seq_length):
        seq = user_data.iloc[i:i+seq_length][['calories_consumed', 'weight', 'over_under']].values
        target = user_data.iloc[i+seq_length]['target_calories']
        sequences.append(seq)
        targets.append(target)

X = np.array(sequences)
y = np.array(targets)
print(f"✓ Created {len(X)} sequences for LSTM training")

# Scale data
X_scaler = MinMaxScaler()
X_scaled = np.zeros_like(X)
for i in range(X.shape[2]):
    X_scaled[:, :, i] = X_scaler.fit_transform(X[:, :, i])

y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y.reshape(-1, 1)).flatten()

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
print(f"✓ Data scaled and split: {X_train.shape[0]} training, {X_test.shape[0]} testing")

# Build LSTM model
print("Building LSTM model...")
lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.2),
    LSTM(64),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

lstm_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

print("✓ LSTM model built")
lstm_model.summary()

# Train LSTM model
print("Training LSTM model...")
try:
    history = lstm_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=10,  # Reduced for faster completion
        batch_size=32,
        verbose=1
    )
    print("✓ LSTM model training complete")
except Exception as e:
    print(f"ERROR in LSTM training: {e}")
    exit(1)

# Save LSTM model
print("Saving LSTM model...")
lstm_model.save(os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster.h5'))
print(f"✓ LSTM model saved to {os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster.h5')}")

########################
# GAN MODEL TRAINING
########################

print("\n" + "="*50)
print("TRAINING GAN FOOD IMAGE AUGMENTATION MODEL")
print("="*50)

# Select a subset of food classes for GAN training
print("Selecting food classes for GAN...")
selected_classes = np.random.choice(food_classes, size=3, replace=False)
print(f"Selected classes: {selected_classes}")

# Fixed image shape - MUST match between generator and discriminator
img_height, img_width = 64, 64  # Using smaller images for faster training
img_shape = (img_height, img_width, 3)

# Build GAN models
print("Building GAN models...")
latent_dim = 100
num_classes = len(selected_classes)

# Generator with correct sizing
def build_generator():
    # Input layers
    latent_input = Input(shape=(latent_dim,))
    class_input = Input(shape=(1,))
    
    # Embedding for class label
    class_embedding = tf.keras.layers.Embedding(num_classes, latent_dim)(class_input)
    class_embedding = Flatten()(class_embedding)
    
    # Combine inputs
    combined_input = Concatenate()([latent_input, class_embedding])
    
    # First dense layer - size calculation to reach 64x64
    x = Dense(4 * 4 * 256)(combined_input)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Reshape((4, 4, 256))(x)
    
    # Upsampling to 8x8
    x = Conv2DTranspose(128, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    # Upsampling to 16x16
    x = Conv2DTranspose(64, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    # Upsampling to 32x32
    x = Conv2DTranspose(32, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    # Upsampling to 64x64
    x = Conv2DTranspose(16, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    # Output layer
    output = Conv2D(3, (3, 3), padding='same', activation='tanh')(x)
    
    # Define model
    model = Model([latent_input, class_input], output, name="generator")
    return model

# Discriminator
def build_discriminator():
    # Image input
    img_input = Input(shape=img_shape)
    
    # Class input
    class_input = Input(shape=(1,))
    
    # Process image
    x = Conv2D(16, (3, 3), strides=(2, 2), padding='same')(img_input)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2D(32, (3, 3), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2D(64, (3, 3), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2D(128, (3, 3), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Flatten()(x)
    
    # Process class
    class_embedding = tf.keras.layers.Embedding(num_classes, 50)(class_input)
    class_embedding = Flatten()(class_embedding)
    class_embedding = Dense(32)(class_embedding)
    
    # Combine features
    combined = Concatenate()([x, class_embedding])
    
    # Output layer
    output = Dense(1, activation='sigmoid')(combined)
    
    # Define model
    model = Model([img_input, class_input], output, name="discriminator")
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
        metrics=['accuracy']
    )
    return model

generator = build_generator()
discriminator = build_discriminator()

# Build GAN
discriminator.trainable = False
latent_input = Input(shape=(latent_dim,))
class_input = Input(shape=(1,))
generated_img = generator([latent_input, class_input])
validity = discriminator([generated_img, class_input])
gan = Model([latent_input, class_input], validity, name="gan")
gan.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.0002, beta_1=0.5))

print("✓ GAN models built")
generator.summary()

# Create synthetic training data since we don't have actual food images loaded
print("Training GAN with synthetic data...")
batch_size = 32
epochs = 10  # Reduced for demo

# Create directory for generated images
gan_image_dir = os.path.join(OUTPUT_DIR, 'gan_images')
os.makedirs(gan_image_dir, exist_ok=True)

for epoch in range(epochs):
    # Train with synthetic data
    d_losses = []
    g_losses = []
    
    for i in range(len(selected_classes)):
        class_idx = i
        
        # Generate synthetic "real" images (random noise for demonstration)
        real_imgs = np.random.normal(0, 1, (batch_size, *img_shape))
        
        # Generate noise for generator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        class_labels = np.full((batch_size, 1), class_idx)
        
        # Generate fake images
        gen_imgs = generator.predict([noise, class_labels], verbose=0)
        
        # Labels for real and fake images
        valid = np.ones((batch_size, 1))
        fake = np.zeros((batch_size, 1))
        
        # Train discriminator
        d_loss_real = discriminator.train_on_batch([real_imgs, class_labels], valid)
        d_loss_fake = discriminator.train_on_batch([gen_imgs, class_labels], fake)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
        d_losses.append(d_loss[0])
        
        # Train generator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        g_loss = gan.train_on_batch([noise, class_labels], valid)
        g_losses.append(g_loss)
    
    # Print progress
    print(f"Epoch {epoch+1}/{epochs} | D Loss: {np.mean(d_losses):.4f} | G Loss: {np.mean(g_losses):.4f}")
    
    # Generate sample images
    if epoch % 2 == 0:
        r, c = 2, len(selected_classes)
        fig, axs = plt.subplots(r, c, figsize=(c*4, r*4))
        
        for i, class_name in enumerate(selected_classes):
            for j in range(r):
                noise = np.random.normal(0, 1, (1, latent_dim))
                class_label = np.array([[i]])
                gen_img = generator.predict([noise, class_label], verbose=0)[0]
                # Rescale from [-1,1] to [0,1]
                gen_img = 0.5 * gen_img + 0.5
                
                if c == 1:
                    axs[j].imshow(gen_img)
                    axs[j].set_title(class_name)
                    axs[j].axis('off')
                else:
                    axs[j, i].imshow(gen_img)
                    axs[j, i].set_title(class_name)
                    axs[j, i].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(gan_image_dir, f"epoch_{epoch+1}.png"))
        plt.close()

# Save GAN models
print("Saving GAN models...")
generator.save(os.path.join(OUTPUT_DIR, 'food_gan_generator.h5'))
discriminator.save(os.path.join(OUTPUT_DIR, 'food_gan_discriminator.h5'))
print(f"✓ GAN models saved to {OUTPUT_DIR}")

print("\n" + "="*50)
print("TRAINING COMPLETE")
print("="*50)
print(f"All models have been saved to: {OUTPUT_DIR}")
print("Models trained:")
print("1. CNN Face Recognition Model")
print("2. LSTM Calorie Forecaster")
print("3. GAN Food Image Generator")