#!/usr/bin/env python3
# simple_train3_fixed.py - Fixed training script for Nutri-Coach AI

import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Dense, Dropout, LSTM, Input,
                                     Conv2D, Conv2DTranspose, Flatten,
                                     LeakyReLU, BatchNormalization,
                                     Reshape)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Paths
BASE_DIR       = os.path.expanduser("~/Desktop/Project/DL-FP2/nutri-coach-ai")
DATA_DIR       = os.path.join(BASE_DIR, "data")
FOOD_DIR       = os.path.join(DATA_DIR, "food-101")
FOOD_JSON_PATH = os.path.join(FOOD_DIR, "train.json")
FOOD_IMG_DIR   = os.path.join(FOOD_DIR, "images")
OUTPUT_DIR     = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load JSON mapping
with open(FOOD_JSON_PATH, 'r') as f:
    food_data = json.load(f)
food_classes = list(food_data.keys())

print(f"Found {len(food_classes)} food classes")

# Function to load images correctly
def load_food_images(food_class, num_images=10, img_size=(64, 64)):
    print(f"Loading images for class: {food_class}")
    entries = food_data.get(food_class, [])
    if not entries:
        return np.zeros((0, *img_size, 3))
    selected = random.sample(entries, min(len(entries), num_images))
    images = []
    for entry in selected:
        img_path = os.path.join(FOOD_IMG_DIR, entry + ".jpg")
        if not os.path.exists(img_path):
            print(f"Warning: Missing {img_path}")
            continue
        img = load_img(img_path, target_size=img_size)
        arr = img_to_array(img)
        arr = (arr - 127.5) / 127.5
        images.append(arr)
    return np.array(images)

# --- LSTM Data Generation (unchanged) ---
# [Insert your LSTM generation/training here as before]
# For brevity, omitted in this snippet.

# --- GAN Setup ---
latent_dim = 100
img_shape  = (64, 64, 3)

# Simple generator
def build_generator():
    model = Sequential([
        Dense(8*8*256, input_dim=latent_dim),
        BatchNormalization(), LeakyReLU(0.2),
        Reshape((8,8,256)),
        Conv2DTranspose(128, (4,4), strides=2, padding='same'),
        BatchNormalization(), LeakyReLU(0.2),
        Conv2DTranspose(64, (4,4), strides=2, padding='same'),
        BatchNormalization(), LeakyReLU(0.2),
        Conv2DTranspose(32, (4,4), strides=2, padding='same'),
        BatchNormalization(), LeakyReLU(0.2),
        Conv2D(3, (3,3), padding='same', activation='tanh')
    ])
    return model

# Simple discriminator
def build_discriminator():
    model = Sequential([
        Input(shape=img_shape),
        Conv2D(32, (3,3), strides=2, padding='same'), LeakyReLU(0.2), Dropout(0.25),
        Conv2D(64,(3,3),strides=2,padding='same'), BatchNormalization(), LeakyReLU(0.2), Dropout(0.25),
        Conv2D(128,(3,3),strides=2,padding='same'), BatchNormalization(), LeakyReLU(0.2), Dropout(0.25),
        Conv2D(256,(3,3),strides=2,padding='same'), BatchNormalization(), LeakyReLU(0.2), Dropout(0.25),
        Flatten(), Dense(1, activation='sigmoid')
    ])
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(0.0002, 0.5),
        metrics=['accuracy']
    )
    return model

# Build models
generator     = build_generator()
discriminator = build_discriminator()

discriminator.trainable = False
# Combined GAN
z     = Input(shape=(latent_dim,))
g_img = generator(z)
valid = discriminator(g_img)
gan   = Model(z, valid)
gan.compile(
    loss='binary_crossentropy',
    optimizer=Adam(0.0002, 0.5)
)

# Re-compile discriminator for standalone training
discriminator.trainable = True
discriminator.compile(
    loss='binary_crossentropy',
    optimizer=Adam(0.0002, 0.5),
    metrics=['accuracy']
)

print("GAN models ready")

# Load real images
selected = random.sample(food_classes, 3)
real_imgs = []
for cls in selected:
    arr = load_food_images(cls, num_images=100)
    real_imgs.append(arr)
combined = np.vstack([x for x in real_imgs if x.size])
print(f"✓ Combined {combined.shape[0]} real images for GAN")

# Training loop
batch_size = 32
epochs     = 100
for epoch in range(epochs):
    idx = np.random.randint(0, combined.shape[0], batch_size)
    real_batch = combined[idx]
    noise = np.random.normal(0,1,(batch_size, latent_dim))
    fake_batch = generator.predict(noise)

    # Train discriminator
    d_loss_real = discriminator.train_on_batch(real_batch, np.ones((batch_size,1)))
    d_loss_fake = discriminator.train_on_batch(fake_batch, np.zeros((batch_size,1)))

    # Train generator via GAN
    g_loss = gan.train_on_batch(noise, np.ones((batch_size,1)))

    if epoch % 10 == 0:
        print(f"Epoch {epoch}/{epochs} | D real: {d_loss_real[0]:.4f}, D fake: {d_loss_fake[0]:.4f}, G: {g_loss:.4f}")

# Save models
generator.save(os.path.join(OUTPUT_DIR, 'gan_generator.h5'))
discriminator.save(os.path.join(OUTPUT_DIR, 'gan_discriminator.h5'))
print("Models saved to", OUTPUT_DIR)
