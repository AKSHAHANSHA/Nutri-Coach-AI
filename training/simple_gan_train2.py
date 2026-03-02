#!/usr/bin/env python3
# simple_train3_fixed.py - Fixed training script for Nutri-Coach AI (train on all classes/images)

import os
import json
import random
import numpy as np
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

# Determine repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
BASE_DIR = REPO_ROOT
OUTPUT_DIR = os.path.join(REPO_ROOT, "models")
DATA_DIR = os.path.join(REPO_ROOT, "data")
FOOD_DIR       = os.path.join(DATA_DIR, "food-101")
FOOD_JSON_PATH = os.path.join(FOOD_DIR, "train.json")
FOOD_IMG_DIR   = os.path.join(FOOD_DIR, "images")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load JSON mapping
with open(FOOD_JSON_PATH, 'r') as f:
    food_data = json.load(f)
print(f"Loaded metadata for {len(food_data)} classes")

# --- LSTM placeholder (if needed) ---
# [Your LSTM training code goes here]

# --- GAN Setup ---
latent_dim = 100
img_shape  = (64, 64, 3)
batch_size = 32
epochs     = 100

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

# Build and compile models
generator     = build_generator()
discriminator = build_discriminator()

discriminator.trainable = False
# Build combined GAN
def build_gan(gen, disc):
    z = Input(shape=(latent_dim,))
    img = gen(z)
    validity = disc(img)
    model = Model(z, validity)
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(0.0002, 0.5)
    )
    return model

gan = build_gan(generator, discriminator)

# Re-enable discriminator for standalone training
discriminator.trainable = True
discriminator.compile(
    loss='binary_crossentropy',
    optimizer=Adam(0.0002, 0.5),
    metrics=['accuracy']
)
print("GAN models ready for training on all data")

# --- Prepare file list for all images ---
all_paths = []
for cls, entries in food_data.items():
    for entry in entries:
        path = os.path.join(FOOD_IMG_DIR, entry + '.jpg')
        if os.path.exists(path):
            all_paths.append(path)
print(f"Found {len(all_paths)} image files for GAN training")

# --- GAN Training Loop ---
for epoch in range(1, epochs + 1):
    # 1) Sample real batch
    batch_paths = random.sample(all_paths, batch_size)
    real_imgs = []
    for p in batch_paths:
        img = load_img(p, target_size=img_shape[:2])
        arr = img_to_array(img)
        arr = (arr - 127.5) / 127.5
        real_imgs.append(arr)
    real_imgs = np.array(real_imgs)

    # 2) Generate fake batch
    noise = np.random.normal(0, 1, (batch_size, latent_dim))
    fake_imgs = generator.predict(noise, verbose=0)

    # 3) Train discriminator
    d_loss_real = discriminator.train_on_batch(real_imgs, np.ones((batch_size, 1)))
    d_loss_fake = discriminator.train_on_batch(fake_imgs, np.zeros((batch_size, 1)))

    # 4) Train generator via GAN
    g_loss = gan.train_on_batch(noise, np.ones((batch_size, 1)))

    if epoch % 10 == 0:
        print(f"Epoch {epoch}/{epochs} | D_real: {d_loss_real[0]:.4f} | D_fake: {d_loss_fake[0]:.4f} | G: {g_loss:.4f}")

# Save models
generator.save(os.path.join(OUTPUT_DIR, 'gan_generator.h5'))
discriminator.save(os.path.join(OUTPUT_DIR, 'gan_discriminator.h5'))
print("Training complete. Models saved to", OUTPUT_DIR)
# Load food classes
food_classes = list(food_data.keys())   