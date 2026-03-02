#!/usr/bin/env python3
# real_data_train.py - Training script with real food images for GAN
# This script trains GAN only with real food images from the Food-101 dataset. for CNN and LSTM models it trained in simpletrain 2

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Dropout, LSTM, Input, Conv2D, Flatten, LeakyReLU
from tensorflow.keras.layers import BatchNormalization, Conv2DTranspose, Reshape, Concatenate
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import random

# Resolve repo root dynamically (repo_root/training/this_script.py → repo_root)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

# Direct paths to your data
DATA_DIR = os.path.join(REPO_ROOT, "data")
FACE_DATA_DIR = os.path.join(DATA_DIR, "lfwpeople")
FOOD_DATA_DIR = os.path.join(DATA_DIR, "food-101")
FOOD_JSON_PATH = os.path.join(FOOD_DATA_DIR, "train.json")
FOOD_IMAGES_DIR = os.path.join(FOOD_DATA_DIR, "images")
OUTPUT_DIR = os.path.join(REPO_ROOT, "models")

print("Starting training script...")
print(f"Data directory: {DATA_DIR}")
print(f"Food dataset: {FOOD_DATA_DIR}")
print(f"Food JSON path: {FOOD_JSON_PATH}")
print(f"Food images directory: {FOOD_IMAGES_DIR}")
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
# FOOD-101 DATA LOADING
########################

# Load food classes from JSON
print("Loading food data from JSON...")
try:
    with open(FOOD_JSON_PATH, 'r') as f:
        food_data = json.load(f)
    food_classes = list(food_data.keys())
    print(f"✓ Successfully loaded {len(food_classes)} food classes")
except Exception as e:
    print(f"ERROR loading JSON: {e}")
    exit(1)

# Function to load and preprocess images
def load_food_images(food_class, num_images=10, img_size=(64, 64)):
    """Load actual food images from the dataset."""
    print(f"Loading images for class: {food_class}")
    
    if food_class not in food_data:
        print(f"Warning: Class {food_class} not found in JSON")
        return []
    
    image_list = food_data[food_class]
    if len(image_list) == 0:
        print(f"Warning: No images found for class {food_class}")
        return []
    
    # Choose a subset of images to load
    selected_images = random.sample(image_list, min(num_images, len(image_list)))
    
    images = []
    for img_name in selected_images:
        try:
            img_path = os.path.join(FOOD_IMAGES_DIR, food_class, f"{img_name}.jpg")
            if not os.path.exists(img_path):
                print(f"Warning: Image not found: {img_path}")
                continue
                
            # Load and preprocess image
            img = load_img(img_path, target_size=img_size)
            img_array = img_to_array(img)
            img_array = (img_array - 127.5) / 127.5  # Normalize to [-1, 1]
            images.append(img_array)
        except Exception as e:
            print(f"Error loading image {img_name}: {e}")
    
    return np.array(images)

########################
# CNN MODEL TRAINING
########################

print("\n" + "="*50)
print("TRAINING CNN FACE RECOGNITION MODEL")
print("="*50)

# Simplified CNN model - Just output a message for now
print("Skipping CNN training for this demonstration")

########################
# LSTM MODEL TRAINING
########################

print("\n" + "="*50)
print("TRAINING LSTM CALORIE FORECASTING MODEL")
print("="*50)

# Create calorie dictionary
print("Assigning calorie values to food classes...")
np.random.seed(42)
food_calories = {}

# Some known food calories
known_calories = {
    'apple_pie': 300, 'pizza': 285, 'sushi': 150, 'hamburger': 550,
    'ice_cream': 270, 'french_fries': 380, 'steak': 450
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
    print("Skipping LSTM training due to error")

# Save LSTM model
print("Saving LSTM model...")
lstm_model.save(os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster.h5'))
print(f"✓ LSTM model saved to {os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster.h5')}")

########################
# GAN MODEL TRAINING WITH REAL FOOD IMAGES
########################

print("\n" + "="*50)
print("TRAINING GAN WITH REAL FOOD IMAGES")
print("="*50)

# Select classes for GAN training
num_gan_classes = 3
selected_classes = random.sample(food_classes, num_gan_classes)
print(f"Selected classes for GAN: {selected_classes}")

# Define GAN parameters
latent_dim = 100
img_shape = (64, 64, 3)
batch_size = 32

# Load real food images for each selected class
real_images_by_class = {}
images_per_class = 100  # Load 100 images per class for GAN training

for food_class in selected_classes:
    real_images_by_class[food_class] = load_food_images(
        food_class, 
        num_images=images_per_class, 
        img_size=(img_shape[0], img_shape[1])
    )
    print(f"✓ Loaded {len(real_images_by_class[food_class])} images for class '{food_class}'")

# Simple Generator
def build_generator(latent_dim):
    model = Sequential([
        # Foundation for 8x8 feature maps
        Dense(8 * 8 * 256, input_dim=latent_dim),
        BatchNormalization(),
        LeakyReLU(0.2),
        Reshape((8, 8, 256)),
        
        # Upsample to 16x16
        Conv2DTranspose(128, (4, 4), strides=(2, 2), padding='same'),
        BatchNormalization(),
        LeakyReLU(0.2),
        
        # Upsample to 32x32
        Conv2DTranspose(64, (4, 4), strides=(2, 2), padding='same'),
        BatchNormalization(),
        LeakyReLU(0.2),
        
        # Upsample to 64x64
        Conv2DTranspose(32, (4, 4), strides=(2, 2), padding='same'),
        BatchNormalization(),
        LeakyReLU(0.2),
        
        # Output layer with tanh activation
        Conv2D(3, (3, 3), activation='tanh', padding='same')
    ])
    return model

# Simple Discriminator
def build_discriminator(img_shape):
    model = Sequential([
        Conv2D(32, (3, 3), strides=(2, 2), padding='same', input_shape=img_shape),
        LeakyReLU(0.2),
        Dropout(0.25),
        
        Conv2D(64, (3, 3), strides=(2, 2), padding='same'),
        BatchNormalization(),
        LeakyReLU(0.2),
        Dropout(0.25),
        
        Conv2D(128, (3, 3), strides=(2, 2), padding='same'),
        BatchNormalization(),
        LeakyReLU(0.2),
        Dropout(0.25),
        
        Conv2D(256, (3, 3), strides=(2, 2), padding='same'),
        BatchNormalization(),
        LeakyReLU(0.2),
        Dropout(0.25),
        
        Flatten(),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
        metrics=['accuracy']
    )
    return model

# Build and compile the GAN
def build_gan(generator, discriminator):
    # Make discriminator not trainable in the combined model
    discriminator.trainable = False
    
    # GAN input (noise) will generate images
    z = Input(shape=(latent_dim,))
    img = generator(z)
    
    # Discriminator determines validity
    valid = discriminator(img)
    
    # Combined model trains generator to fool discriminator
    combined = Model(z, valid)
    combined.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=0.0002, beta_1=0.5)
    )
    return combined

print("Building GAN models...")
generator = build_generator(latent_dim)
discriminator = build_discriminator(img_shape)
gan = build_gan(generator, discriminator)

print("✓ GAN models built")
generator.summary()

# Create directory for generated images
gan_image_dir = os.path.join(OUTPUT_DIR, 'gan_images')
os.makedirs(gan_image_dir, exist_ok=True)

# Combine all real images for training
all_real_images = []
for food_class in selected_classes:
    all_real_images.extend(real_images_by_class[food_class])

if len(all_real_images) == 0:
    print("ERROR: No real images loaded for GAN training")
    exit(1)

all_real_images = np.array(all_real_images)
print(f"✓ Combined {len(all_real_images)} real images for GAN training")

# Training parameters
epochs = 100
sample_interval = 10

print("Training GAN model with real food images...")
try:
    # Training loop
    for epoch in range(epochs):
        # ---------------------
        #  Train Discriminator
        # ---------------------
        
        # Select a random batch of real images
        idx = np.random.randint(0, all_real_images.shape[0], batch_size)
        real_imgs = all_real_images[idx]
        
        # Generate a batch of fake images
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        gen_imgs = generator.predict(noise, verbose=0)
        
        # Train the discriminator
        d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((batch_size, 1)))
        d_loss_fake = discriminator.train_on_batch(gen_imgs, np.zeros((batch_size, 1)))
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
        
        # ---------------------
        #  Train Generator
        # ---------------------
        
        # Generate new noise for generator training
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        
        # Train the generator (to have the discriminator label samples as valid)
        g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))
        
        # Print progress
        if epoch % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} | D Loss: {d_loss[0]:.4f} | G Loss: {g_loss:.4f}")
        
        # Save generated images at intervals
        if epoch % sample_interval == 0:
            r, c = 3, 3
            noise = np.random.normal(0, 1, (r * c, latent_dim))
            gen_imgs = generator.predict(noise, verbose=0)
            
            # Rescale images from [-1, 1] to [0, 1]
            gen_imgs = 0.5 * gen_imgs + 0.5
            
            fig, axs = plt.subplots(r, c, figsize=(12, 12))
            cnt = 0
            for i in range(r):
                for j in range(c):
                    axs[i, j].imshow(gen_imgs[cnt])
                    axs[i, j].axis('off')
                    cnt += 1
            plt.savefig(os.path.join(gan_image_dir, f"epoch_{epoch+1}.png"))
            plt.close()
    
    # Save the models
    generator.save(os.path.join(OUTPUT_DIR, 'food_gan_generator.h5'))
    discriminator.save(os.path.join(OUTPUT_DIR, 'food_gan_discriminator.h5'))
    print(f"✓ GAN models saved to {OUTPUT_DIR}")

except Exception as e:
    print(f"ERROR in GAN training: {e}")
    import traceback
    traceback.print_exc()
    print("GAN training failed, but continuing with the script")

print("\n" + "="*50)
print("TRAINING COMPLETE")
print("="*50)
print(f"All models have been saved to: {OUTPUT_DIR}")
print("Models trained:")
print("1. LSTM Calorie Forecaster")
print("2. GAN Food Image Generator (trained on real food images)")