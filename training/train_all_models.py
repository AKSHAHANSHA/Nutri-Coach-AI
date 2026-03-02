#!/usr/bin/env python3
# train_all_models.py - Comprehensive training script for Nutri-Coach AI

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (Dense, Dropout, Flatten, Input, Conv2D, MaxPooling2D, 
                                    BatchNormalization, LeakyReLU, Reshape, Conv2DTranspose,
                                    LSTM, Bidirectional, Concatenate, GlobalAveragePooling2D)
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# Set paths based on your specified directory
BASE_DATA_DIR = "/Users/Alifka_Roosseo/Desktop/Project/DL-FP2/nutri-coach-ai/data"
FACE_DATA_DIR = os.path.join(BASE_DATA_DIR, "lfwpeople")
FOOD_DATA_DIR = os.path.join(BASE_DATA_DIR, "food-101")
FOOD_JSON_PATH = os.path.join(FOOD_DATA_DIR, "train.json")
OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DATA_DIR), "models")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

###########################################
# PART 1: CNN for Face Recognition
###########################################

def load_face_dataset(data_dir, img_size=(128, 128), batch_size=32):
    """Load and preprocess the LFW face dataset."""
    print("Loading face dataset...")
    
    # Use ImageDataGenerator for data augmentation and loading
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )
    
    # Load validation data
    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )
    
    print(f"Found {train_generator.num_classes} face classes")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {validation_generator.samples}")
    
    return train_generator, validation_generator

def build_face_recognition_model(input_shape, num_classes):
    """Build CNN model for face recognition."""
    base_model = EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape
    )
    
    # Freeze early layers
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # Build model
    inputs = Input(shape=input_shape)
    x = base_model(inputs)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_face_recognition_model(data_dir, epochs=20, batch_size=32, img_size=(128, 128)):
    """Train the face recognition model."""
    # Load dataset
    train_generator, validation_generator = load_face_dataset(
        data_dir, img_size=img_size, batch_size=batch_size
    )
    
    # Build model
    model = build_face_recognition_model(
        input_shape=(img_size[0], img_size[1], 3),
        num_classes=train_generator.num_classes
    )
    
    print("Face Recognition Model Summary:")
    model.summary()
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        os.path.join(OUTPUT_DIR, 'face_recognition_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // batch_size,
        epochs=epochs,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )
    
    # Save model
    model.save(os.path.join(OUTPUT_DIR, 'face_recognition_final.h5'))
    print(f"Face recognition model saved to {os.path.join(OUTPUT_DIR, 'face_recognition_final.h5')}")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Face Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Face Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'face_training_history.png'))
    
    return model, history

###########################################
# PART 2: LSTM/RNN for Food Calorie Forecasting
###########################################

def load_food_101_json(json_path):
    """Load the Food-101 dataset from JSON file."""
    print(f"Loading Food-101 data from JSON: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Extract food classes from the JSON (keys of the dictionary)
    food_classes = list(data.keys())
    print(f"Found {len(food_classes)} food classes in JSON")
    
    # Assign estimated calories (simplified)
    np.random.seed(42)  # For reproducibility
    food_calories = {}
    
    # Define some common foods with more realistic calorie values
    known_calories = {
        'apple_pie': 300,
        'baby_back_ribs': 450,
        'baklava': 334,
        'beef_carpaccio': 180,
        'beef_tartare': 200,
        'beet_salad': 120,
        'beignets': 350,
        'bibimbap': 560,
        'bread_pudding': 400,
        'breakfast_burrito': 350,
        'bruschetta': 170,
        'caesar_salad': 200,
        'cannoli': 230,
        'caprese_salad': 180,
        'carrot_cake': 350,
        'ceviche': 120,
        'cheesecake': 400,
        'cheese_plate': 500,
        'chicken_curry': 350,
        'chicken_quesadilla': 450,
        'chicken_wings': 290,
        'chocolate_cake': 370,
        'chocolate_mousse': 250,
        'churros': 300,
        'clam_chowder': 230,
        'club_sandwich': 500,
        'crab_cakes': 290,
        'creme_brulee': 300,
        'croque_madame': 450,
        'cup_cakes': 320,
        'deviled_eggs': 140,
        'donuts': 250,
        'dumplings': 340,
        'edamame': 120,
        'eggs_benedict': 550,
        'escargots': 250,
        'falafel': 330,
        'filet_mignon': 380,
        'fish_and_chips': 700,
        'foie_gras': 370,
        'french_fries': 380,
        'french_onion_soup': 280,
        'french_toast': 400,
        'fried_calamari': 320,
        'fried_rice': 330,
        'frozen_yogurt': 200,
        'garlic_bread': 350,
        'gnocchi': 300,
        'greek_salad': 180,
        'grilled_cheese_sandwich': 350,
        'grilled_salmon': 280,
        'guacamole': 240,
        'gyoza': 300,
        'hamburger': 550,
        'hot_and_sour_soup': 100,
        'hot_dog': 290,
        'huevos_rancheros': 470,
        'hummus': 350,
        'ice_cream': 270,
        'lasagna': 380,
        'lobster_bisque': 320,
        'lobster_roll_sandwich': 480,
        'macaroni_and_cheese': 350,
        'macarons': 170,
        'miso_soup': 60,
        'mussels': 150,
        'nachos': 600,
        'omelette': 330,
        'onion_rings': 320,
        'oysters': 120,
        'pad_thai': 380,
        'paella': 430,
        'pancakes': 350,
        'panna_cotta': 190,
        'peking_duck': 400,
        'pho': 380,
        'pizza': 300,
        'pork_chop': 330,
        'poutine': 760,
        'prime_rib': 450,
        'pulled_pork_sandwich': 550,
        'ramen': 500,
        'ravioli': 320,
        'red_velvet_cake': 370,
        'risotto': 350,
        'samosa': 250,
        'sashimi': 130,
        'scallops': 140,
        'seaweed_salad': 70,
        'shrimp_and_grits': 350,
        'spaghetti_bolognese': 380,
        'spaghetti_carbonara': 440,
        'spring_rolls': 350,
        'steak': 450,
        'strawberry_shortcake': 320,
        'sushi': 350,
        'tacos': 320,
        'takoyaki': 300,
        'tiramisu': 380,
        'tuna_tartare': 180,
        'waffles': 400
    }
    
    # Assign calories to each food class
    for food in food_classes:
        if food in known_calories:
            food_calories[food] = known_calories[food]
        else:
            # Random value between 100-800 for foods not in our list
            food_calories[food] = np.random.randint(100, 800)
    
    return food_classes, food_calories, data

def prepare_food_data_for_lstm(json_path, output_csv_path=None):
    """
    Prepare food data for LSTM training by:
    1. Loading food classes from JSON
    2. Assigning estimated calories to each food class
    3. Creating synthetic user data with food consumption patterns
    4. Generating time series data for calorie forecasting
    """
    print("Preparing food data for LSTM...")
    
    # Load food classes and calorie estimates
    food_classes, food_calories, _ = load_food_101_json(json_path)
    
    # Generate synthetic user data
    num_users = 100
    days_per_user = 30
    
    all_user_data = []
    
    for user_id in range(num_users):
        # Initial weight between 50-100 kg
        weight = np.random.uniform(50, 100)
        
        # Target calories based on weight (simplified BMR calculation)
        target_calories = weight * 24 * 1.2  # Simplified BMR * activity factor
        
        for day in range(days_per_user):
            # User eats 3-5 meals per day
            daily_meals = np.random.choice(food_classes, size=np.random.randint(3, 6))
            calories_consumed = sum(food_calories[meal] for meal in daily_meals)
            
            # Weight changes based on calorie surplus/deficit
            # Simplified: 7700 calorie deficit = 1kg weight loss
            weight_change = (calories_consumed - target_calories) / 7700
            weight += weight_change
            
            # Determine if over/under target
            if calories_consumed < target_calories * 0.9:
                over_under = 0  # under
            elif calories_consumed > target_calories * 1.1:
                over_under = 2  # over
            else:
                over_under = 1  # on target
            
            # Add to dataset
            all_user_data.append({
                'user_id': f"user_{user_id}",
                'day': day,
                'calories_consumed': calories_consumed,
                'weight': weight,
                'target_calories': target_calories,
                'over_under': over_under
            })
    
    # Convert to DataFrame
    df = pd.DataFrame(all_user_data)
    
    # Save to CSV if path provided
    if output_csv_path:
        df.to_csv(output_csv_path, index=False)
        print(f"Synthetic food data saved to {output_csv_path}")
    
    return df

def create_lstm_sequences(df, seq_length=14):
    """Create sequences for LSTM training from the time series data."""
    sequences = []
    targets = []
    
    for user_id, user_data in df.groupby('user_id'):
        if len(user_data) < seq_length + 1:  # Need at least seq_length+1 days
            continue
        
        # Sort by day
        user_data = user_data.sort_values('day').reset_index(drop=True)
        
        # Create sequences
        for i in range(len(user_data) - seq_length):
            # Input sequence: [calories_consumed, weight, over_under]
            seq = user_data.iloc[i:i+seq_length][['calories_consumed', 'weight', 'over_under']].values
            
            # Target: next day's recommended calorie budget (use target_calories as ground truth)
            target = user_data.iloc[i+seq_length]['target_calories']
            
            sequences.append(seq)
            targets.append(target)
    
    # Convert to numpy arrays
    X = np.array(sequences)
    y = np.array(targets)
    
    return X, y

def build_lstm_model(input_shape):
    """Build LSTM model for calorie forecasting."""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)  # Output: predicted calorie budget
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_lstm_model(json_path, epochs=50, batch_size=32, seq_length=14):
    """Train the LSTM model for calorie forecasting."""
    # Prepare data
    synthetic_data_path = os.path.join(OUTPUT_DIR, 'synthetic_food_data.csv')
    
    if os.path.exists(synthetic_data_path):
        print(f"Loading existing synthetic data from {synthetic_data_path}")
        df = pd.read_csv(synthetic_data_path)
    else:
        df = prepare_food_data_for_lstm(json_path, synthetic_data_path)
    
    # Create sequences
    X, y = create_lstm_sequences(df, seq_length)
    print(f"Created {len(X)} sequences for LSTM training")
    
    # Scale data
    X_scaler = MinMaxScaler()
    X_scaled = np.zeros_like(X)
    for i in range(X.shape[2]):
        X_scaled[:, :, i] = X_scaler.fit_transform(X[:, :, i])
    
    y_scaler = MinMaxScaler()
    y_scaled = y_scaler.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, random_state=42
    )
    
    # Build model
    model = build_lstm_model(input_shape=(X.shape[1], X.shape[2]))
    
    print("LSTM Model Summary:")
    model.summary()
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster.h5'),
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=5,
        min_lr=1e-6,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )
    
    # Save model
    model.save(os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster_final.h5'))
    print(f"LSTM model saved to {os.path.join(OUTPUT_DIR, 'lstm_calorie_forecaster_final.h5')}")
    
    # Save scalers for inference
    import pickle
    with open(os.path.join(OUTPUT_DIR, 'lstm_x_scaler.pkl'), 'wb') as f:
        pickle.dump(X_scaler, f)
    
    with open(os.path.join(OUTPUT_DIR, 'lstm_y_scaler.pkl'), 'wb') as f:
        pickle.dump(y_scaler, f)
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['mae'])
    plt.plot(history.history['val_mae'])
    plt.title('LSTM Model MAE')
    plt.ylabel('MAE')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('LSTM Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'lstm_training_history.png'))
    
    return model, history, (X_scaler, y_scaler)

###########################################
# PART 3: GAN for Food Image Augmentation
###########################################

class Food101Dataset(tf.keras.utils.Sequence):
    """Custom dataset for loading Food-101 images from JSON."""
    def __init__(self, json_data, food_dir, class_name, batch_size=32, img_size=(128, 128), augment=True):
        self.json_data = json_data[class_name]
        self.food_dir = food_dir
        self.class_name = class_name
        self.batch_size = batch_size
        self.img_size = img_size
        self.augment = augment
        self.on_epoch_end()
        
        # Define augmentations
        if self.augment:
            self.augmentations = tf.keras.Sequential([
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.2),
                tf.keras.layers.RandomZoom(0.1),
                tf.keras.layers.RandomBrightness(0.2),
                tf.keras.layers.RandomContrast(0.2),
            ])
        
    def __len__(self):
        return len(self.json_data) // self.batch_size
    
    def __getitem__(self, idx):
        # Get batch indices
        indices = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        # Initialize batch arrays
        batch_x = np.zeros((self.batch_size, self.img_size[0], self.img_size[1], 3), dtype=np.float32)
        
        # Load images
        for i, img_idx in enumerate(indices):
            img_path = os.path.join(self.food_dir, 'images', self.class_name, 
                                    self.json_data[img_idx] + '.jpg')
            
            # Load and preprocess image
            try:
                img = load_img(img_path, target_size=self.img_size)
                img_array = img_to_array(img) / 255.0  # Normalize to [0,1]
                
                # Apply augmentations if enabled
                if self.augment:
                    img_array = self.augmentations(tf.expand_dims(img_array, 0))[0]
                
                batch_x[i] = img_array
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
                # Use a blank image as fallback
                batch_x[i] = np.zeros((self.img_size[0], self.img_size[1], 3))
        
        # Create labels (all ones for GAN training)
        batch_y = np.ones((self.batch_size, 1))
        
        return batch_x, batch_y
    
    def on_epoch_end(self):
        # Shuffle indices at the end of each epoch
        self.indices = np.arange(len(self.json_data))
        np.random.shuffle(self.indices)

def load_food_dataset_for_gan(json_path, food_data_dir, num_classes=5, img_size=(128, 128), batch_size=32):
    """Load food dataset for GAN training using JSON file."""
    print("Loading food dataset for GAN...")
    
    # Load JSON data
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    # Select a subset of classes for GAN training
    food_classes = list(json_data.keys())
    selected_classes = np.random.choice(food_classes, size=num_classes, replace=False)
    
    print(f"Training GAN on these food classes: {selected_classes}")
    
    # Create data generators for each class
    class_generators = {}
    for class_name in selected_classes:
        class_generators[class_name] = Food101Dataset(
            json_data, food_data_dir, class_name, 
            batch_size=batch_size, img_size=img_size
        )
    
    # Create class mapping
    class_to_idx = {name: i for i, name in enumerate(selected_classes)}
    
    return class_generators, class_to_idx, selected_classes

def build_gan_generator(latent_dim, num_classes):
    """Build generator model for the conditional GAN."""
    # Input layers
    latent_input = Input(shape=(latent_dim,))
    class_input = Input(shape=(1,), dtype='int32')
    
    # Embedding for class label
    class_embedding = tf.keras.layers.Embedding(num_classes, latent_dim)(class_input)
    class_embedding = Flatten()(class_embedding)
    
    # Combine inputs
    combined_input = Concatenate()([latent_input, class_embedding])
    
    # First dense layer
    x = Dense(7 * 7 * 256)(combined_input)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Reshape((7, 7, 256))(x)
    
    # Transposed convolution layers
    x = Conv2DTranspose(128, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2DTranspose(64, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2DTranspose(32, (4, 4), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    # Output layer
    output = Conv2D(3, (3, 3), padding='same', activation='tanh')(x)
    
    # Define model
    model = Model([latent_input, class_input], output)
    return model

def build_gan_discriminator(img_shape, num_classes):
    """Build discriminator model for the conditional GAN."""
    # Image input
    img_input = Input(shape=img_shape)
    
    # Class input
    class_input = Input(shape=(1,), dtype='int32')
    
    # Process image
    x = Conv2D(32, (3, 3), strides=(2, 2), padding='same')(img_input)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2D(64, (3, 3), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2D(128, (3, 3), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Conv2D(256, (3, 3), strides=(2, 2), padding='same')(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    x = Flatten()(x)
    
    # Process class
    class_embedding = tf.keras.layers.Embedding(num_classes, 50)(class_input)
    class_embedding = Flatten()(class_embedding)
    class_embedding = Dense(x.shape[1])(class_embedding)
    
    # Combine features
    combined = Concatenate()([x, class_embedding])
    
    # Output layer
    output = Dense(1, activation='sigmoid')(combined)
    
    # Define model
    model = Model([img_input, class_input], output)
    model.compile(
        loss='binary_crossentropy',
        optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
        metrics=['accuracy']
    )
    return model

def train_gan_model(json_path, food_data_dir, epochs=100, batch_size=32, latent_dim=100, 
                   img_size=(128, 128), sample_interval=20):
    """Train the GAN model for food image augmentation."""
    # Load dataset
    class_generators, class_to_idx, class_names = load_food_dataset_for_gan(
        json_path, food_data_dir, img_size=img_size, batch_size=batch_size
    )
    
    num_classes = len(class_names)
    
    # Build models
    generator = build_gan_generator(latent_dim, num_classes)
    discriminator = build_gan_discriminator(img_shape=(img_size[0], img_size[1], 3), num_classes=num_classes)
    
    # Build GAN model
    discriminator.trainable = False
    latent_input = Input(shape=(latent_dim,))
    class_input = Input(shape=(1,), dtype='int32')
    generated_img = generator([latent_input, class_input])
    validity = discriminator([generated_img, class_input])
    gan = Model([latent_input, class_input], validity)
    gan.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.0002, beta_1=0.5))
    
    print("GAN Generator Summary:")
    generator.summary()
    
    print("GAN Discriminator Summary:")
    discriminator.summary()
    
    # Create directory for generated images
    os.makedirs(os.path.join(OUTPUT_DIR, 'gan_generated_images'), exist_ok=True)
    
    # Create directory for synthetic dataset
    synthetic_dir = os.path.join(OUTPUT_DIR, 'synthetic_food_images')
    os.makedirs(synthetic_dir, exist_ok=True)
    for class_name in class_names:
        os.makedirs(os.path.join(synthetic_dir, class_name), exist_ok=True)
    
    # Training loop
    for epoch in range(epochs):
        # Train discriminator
        d_losses = []
        g_losses = []
        
        for class_name, data_generator in class_generators.items():
            class_idx = class_to_idx[class_name]
            
            # Get a batch of real images
            try:
                real_imgs, _ = data_generator[np.random.randint(0, len(data_generator))]
                batch_size = real_imgs.shape[0]
                
                # Transform to [-1, 1] for GAN training
                real_imgs = real_imgs * 2.0 - 1.0
                
                # Generate fake images
                noise = np.random.normal(0, 1, (batch_size, latent_dim))
                class_labels = np.full((batch_size, 1), class_idx, dtype=np.int32)
                gen_imgs = generator.predict([noise, class_labels], verbose=0)
                
                # Labels for real and fake images
                valid = np.ones((batch_size, 1))
                fake = np.zeros((batch_size, 1))
                
                # Train discriminator
                d_loss_real = discriminator.train_on_batch(
                    [real_imgs, class_labels], valid
                )
                d_loss_fake = discriminator.train_on_batch(
                    [gen_imgs, class_labels], fake
                )
                d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
                d_losses.append(d_loss[0])
                
                # Train generator
                noise = np.random.normal(0, 1, (batch_size, latent_dim))
                class_labels = np.full((batch_size, 1), class_idx, dtype=np.int32)
                valid = np.ones((batch_size, 1))
                
                # Train generator to fool discriminator
                g_loss = gan.train_on_batch([noise, class_labels], valid)
                g_losses.append(g_loss)
                
            except Exception as e:
                print(f"Error in training batch for class {class_name}: {e}")
                continue
        
        # Print progress
        if epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs} | D Loss: {np.mean(d_losses):.4f} | G Loss: {np.mean(g_losses):.4f}")
        
        # Generate sample images
        if epoch % sample_interval == 0:
            # Generate sample images for each class
            r, c = 2, num_classes
            fig, axs = plt.subplots(r, c, figsize=(c*4, r*4))
            
            for i, class_name in enumerate(class_names):
                class_idx = class_to_idx[class_name]
                for j in range(r):
                    noise = np.random.normal(0, 1, (1, latent_dim))
                    class_label = np.array([[class_idx]])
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
            fig.savefig(os.path.join(OUTPUT_DIR, f"gan_generated_images/epoch_{epoch}.png"))
            plt.close()
    
    # Generate synthetic dataset (100 images per class for demo purposes)
    print("Generating synthetic dataset...")
    for class_name in class_names:
        class_idx = class_to_idx[class_name]
        class_dir = os.path.join(synthetic_dir, class_name)
        
        for i in range(100):  # Reduced for demo
            noise = np.random.normal(0, 1, (1, latent_dim))
            class_label = np.array([[class_idx]])
            gen_img = generator.predict([noise, class_label], verbose=0)[0]
            
            # Rescale from [-1,1] to [0,1]
            gen_img = 0.5 * gen_img + 0.5
            gen_img = (gen_img * 255).astype(np.uint8)
            
            # Save image
            plt.imsave(os.path.join(class_dir, f"synthetic_{i}.jpg"), gen_img)
            
            if i % 20 == 0:
                print(f"Generated {i} images for {class_name}")
    
    # Save models
    generator.save(os.path.join(OUTPUT_DIR, 'food_gan_generator.h5'))
    discriminator.save(os.path.join(OUTPUT_DIR, 'food_gan_discriminator.h5'))
    print(f"GAN models saved to {OUTPUT_DIR}")
    
    return generator, discriminator, gan

###########################################
# Main Function
###########################################

def main():
    parser = argparse.ArgumentParser(description='Train ML models for Nutri-Coach AI')
    parser.add_argument('--model', type=str, required=True, choices=['cnn', 'lstm', 'gan', 'all'],
                       help='Which model to train: cnn (face recognition), lstm (calorie forecasting), gan (food augmentation), or all')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--img_size', type=int, default=128, help='Image size for training (square)')
    
    args = parser.parse_args()
    
    # Check if data directories exist
    if not os.path.exists(FACE_DATA_DIR):
        print(f"Error: Face dataset directory not found at {FACE_DATA_DIR}")
        print("Please download and extract the LFW-People dataset")
        return
    
    if not os.path.exists(FOOD_JSON_PATH):
        print(f"Error: Food-101 JSON file not found at {FOOD_JSON_PATH}")
        print("Please ensure train.json is in the Food-101 directory")
        return
    
    # Train models based on user input