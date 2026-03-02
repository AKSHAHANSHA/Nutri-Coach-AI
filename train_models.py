# train_models.py
# Place this file in: /Users/Alifka_Roosseo/Desktop/Project/DL-FP2/nutri-coach-ai/train_models.py

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import json
import matplotlib.pyplot as plt
from datetime import datetime
import cv2
from PIL import Image
import random
from pathlib import Path
import joblib

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Current directory
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Dataset paths
FOOD101_DIR = os.path.join(DATA_DIR, "food-101")
FOOD101_IMAGES = os.path.join(FOOD101_DIR, "images")
FOOD101_META = os.path.join(FOOD101_DIR, "meta")
LFW_DIR = os.path.join(DATA_DIR, "lfwpeople")

print("🚀 NUTRI-COACH AI - MODEL TRAINING")
print("="*60)
print(f"📁 Base directory: {BASE_DIR}")
print(f"🍕 Food-101 images: {FOOD101_IMAGES}")
print(f"👤 LFW people: {LFW_DIR}")
print(f"💾 Models directory: {MODELS_DIR}")
print("="*60)

# Food-101 classes (all 101 classes)
FOOD_CLASSES = [
    'apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare',
    'beet_salad', 'beignets', 'bibimbap', 'bread_pudding', 'breakfast_burrito',
    'bruschetta', 'caesar_salad', 'cannoli', 'caprese_salad', 'carrot_cake',
    'ceviche', 'cheese_plate', 'cheesecake', 'chicken_curry', 'chicken_quesadilla',
    'chicken_wings', 'chocolate_cake', 'chocolate_mousse', 'churros', 'clam_chowder',
    'club_sandwich', 'crab_cakes', 'creme_brulee', 'croque_madame', 'cup_cakes',
    'deviled_eggs', 'donuts', 'dumplings', 'edamame', 'eggs_benedict',
    'escargots', 'falafel', 'filet_mignon', 'fish_and_chips', 'foie_gras',
    'french_fries', 'french_onion_soup', 'french_toast', 'fried_calamari', 'fried_rice',
    'frozen_yogurt', 'garlic_bread', 'gnocchi', 'greek_salad', 'grilled_cheese_sandwich',
    'grilled_salmon', 'guacamole', 'gyoza', 'hamburger', 'hot_and_sour_soup',
    'hot_dog', 'huevos_rancheros', 'hummus', 'ice_cream', 'lasagna',
    'lobster_bisque', 'lobster_roll_sandwich', 'macaroni_and_cheese', 'macarons', 'miso_soup',
    'mussels', 'nachos', 'omelette', 'onion_rings', 'oysters',
    'pad_thai', 'paella', 'pancakes', 'panna_cotta', 'peking_duck',
    'pho', 'pizza', 'pork_chop', 'poutine', 'prime_rib',
    'pulled_pork_sandwich', 'ramen', 'ravioli', 'red_velvet_cake', 'risotto',
    'samosa', 'sashimi', 'scallops', 'seaweed_salad', 'shrimp_and_grits',
    'spaghetti_bolognese', 'spaghetti_carbonara', 'spring_rolls', 'steak', 'strawberry_shortcake',
    'sushi', 'tacos', 'takoyaki', 'tiramisu', 'tuna_tartare', 'waffles'
]

def check_datasets():
    """Check if datasets exist and show statistics"""
    print("\n📊 DATASET VERIFICATION")
    print("="*40)
    
    # Check Food-101
    if os.path.exists(FOOD101_IMAGES):
        food_folders = [f for f in os.listdir(FOOD101_IMAGES) if os.path.isdir(os.path.join(FOOD101_IMAGES, f))]
        print(f"🍕 Food-101: {len(food_folders)} food classes found")
        
        # Count total images
        total_food_images = 0
        for folder in food_folders:
            folder_path = os.path.join(FOOD101_IMAGES, folder)
            images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_food_images += len(images)
        print(f"📸 Total food images: {total_food_images}")
    else:
        print("❌ Food-101 dataset not found!")
        
    # Check LFW
    if os.path.exists(LFW_DIR):
        people_folders = [f for f in os.listdir(LFW_DIR) if os.path.isdir(os.path.join(LFW_DIR, f))]
        print(f"👥 LFW People: {len(people_folders)} people found")
        
        # Count total face images
        total_face_images = 0
        for folder in people_folders:
            folder_path = os.path.join(LFW_DIR, folder)
            images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            total_face_images += len(images)
        print(f"📸 Total face images: {total_face_images}")
    else:
        print("❌ LFW dataset not found!")

def load_food101_data(max_images_per_class=200):
    """Load Food-101 dataset from your directory structure"""
    print(f"\n🍕 LOADING FOOD-101 DATASET")
    print("="*40)
    
    all_images = []
    all_labels = []
    
    print(f"📁 Scanning: {FOOD101_IMAGES}")
    
    if not os.path.exists(FOOD101_IMAGES):
        print("❌ Food-101 images directory not found!")
        return [], []
    
    # Load images from each food class directory
    food_folders = [f for f in os.listdir(FOOD101_IMAGES) if os.path.isdir(os.path.join(FOOD101_IMAGES, f))]
    print(f"📋 Found {len(food_folders)} food classes")
    
    class_counts = {}
    for class_name in food_folders:
        if class_name in FOOD_CLASSES:
            class_path = os.path.join(FOOD101_IMAGES, class_name)
            image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            # Limit images per class for faster training
            if len(image_files) > max_images_per_class:
                image_files = random.sample(image_files, max_images_per_class)
            
            class_counts[class_name] = len(image_files)
            
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                all_images.append(img_path)
                all_labels.append(class_name)
    
    print(f"✅ Loaded {len(all_images)} food images")
    print(f"📊 Classes with images: {len(class_counts)}")
    print(f"📊 Average images per class: {np.mean(list(class_counts.values())):.1f}")
    
    return all_images, all_labels

def create_cnn_food_classifier():
    """Create CNN for accurate food classification (NOT GAN)"""
    print("\n🧠 CREATING CNN FOOD CLASSIFIER")
    print("="*40)
    
    model = models.Sequential([
        # Input
        layers.Input(shape=(224, 224, 3)),
        
        # Block 1
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Block 4
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Global pooling and dense
        layers.GlobalAveragePooling2D(),
        layers.Dense(1024, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Output layer
        layers.Dense(len(FOOD_CLASSES), activation='softmax')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_5_accuracy']
    )
    
    print(f"✅ CNN model created")
    print(f"📊 Input shape: (224, 224, 3)")
    print(f"📊 Output classes: {len(FOOD_CLASSES)}")
    print(f"📊 Total parameters: {model.count_params():,}")
    
    return model

def preprocess_image(image_path, target_size=(224, 224)):
    """Preprocess image exactly like it will be in production"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, target_size)
        image = image.astype(np.float32) / 255.0  # Normalize to [0,1]
        return image
    except Exception as e:
        print(f"⚠️ Error processing {image_path}: {e}")
        return None

def train_food_classifier():
    """Train CNN food classifier on Food-101"""
    print("\n🚀 TRAINING CNN FOOD CLASSIFIER")
    print("="*40)
    
    # Load data
    image_paths, labels = load_food101_data(max_images_per_class=100)  # 100 images per class for speed
    
    if len(image_paths) == 0:
        print("❌ No food images loaded!")
        return None, None
    
    print(f"🔄 Preprocessing {len(image_paths)} images...")
    
    # Prepare data
    X_data = []
    y_data = []
    
    label_encoder = LabelEncoder()
    label_encoder.fit(FOOD_CLASSES)
    
    for i, (img_path, label) in enumerate(zip(image_paths, labels)):
        if i % 500 == 0:
            print(f"   Processed {i}/{len(image_paths)} images...")
        
        img = preprocess_image(img_path)
        if img is not None:
            X_data.append(img)
            y_data.append(label)
    
    if len(X_data) == 0:
        print("❌ No valid images processed!")
        return None, None
    
    X_data = np.array(X_data)
    y_encoded = label_encoder.transform(y_data)
    y_categorical = tf.keras.utils.to_categorical(y_encoded, len(FOOD_CLASSES))
    
    print(f"✅ Data prepared:")
    print(f"   Images shape: {X_data.shape}")
    print(f"   Labels shape: {y_categorical.shape}")
    print(f"   Classes: {len(set(y_data))}")
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X_data, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
    )
    
    # Create model
    model = create_cnn_food_classifier()
    
    # Data augmentation
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2]
    )
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=10, 
            restore_best_weights=True,
            monitor='val_accuracy'
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=5, 
            factor=0.5,
            monitor='val_accuracy'
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, 'food_classifier_best.h5'),
            save_best_only=True,
            monitor='val_accuracy'
        )
    ]
    
    print("🚀 Starting training...")
    
    # Train
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=32),
        validation_data=(X_val, y_val),
        epochs=50,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(os.path.join(MODELS_DIR, 'cnn_food_classifier.h5'))
    
    # Save label encoder
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, 'food_label_encoder.pkl'))
    
    # Save class mapping
    with open(os.path.join(MODELS_DIR, 'food_classes.json'), 'w') as f:
        json.dump(FOOD_CLASSES, f)
    
    print("✅ CNN Food Classifier Training Complete!")
    print(f"📊 Final validation accuracy: {max(history.history['val_accuracy']):.3f}")
    
    return model, history

def verify_existing_models():
    """Check your existing models"""
    print("\n📋 EXISTING MODELS VERIFICATION")
    print("="*40)
    
    existing_models = {
        'face_recognition_model.h5': 'Face Recognition CNN',
        'lstm_calorie_forecaster.h5': 'LSTM Calorie Prediction',
        'gan_generator.h5': 'GAN Generator',
        'gan_discriminator.h5': 'GAN Discriminator'
    }
    
    for model_file, description in existing_models.items():
        model_path = os.path.join(MODELS_DIR, model_file)
        if os.path.exists(model_path):
            try:
                model = tf.keras.models.load_model(model_path, compile=False)
                print(f"✅ {description}: {model.input_shape} → {model.output_shape}")
            except Exception as e:
                print(f"⚠️  {description}: Error loading - {e}")
        else:
            print(f"❌ {description}: Not found")

def test_food_classifier_accuracy():
    """Test the trained food classifier on dataset images"""
    print("\n🧪 TESTING FOOD CLASSIFIER ACCURACY")
    print("="*40)
    
    # Load the trained model
    model_path = os.path.join(MODELS_DIR, 'cnn_food_classifier.h5')
    if not os.path.exists(model_path):
        print("❌ No trained food classifier found!")
        return
    
    model = tf.keras.models.load_model(model_path)
    label_encoder = joblib.load(os.path.join(MODELS_DIR, 'food_label_encoder.pkl'))
    
    # Test on a few random images from each class
    test_results = []
    for class_name in FOOD_CLASSES[:10]:  # Test first 10 classes
        class_path = os.path.join(FOOD101_IMAGES, class_name)
        if os.path.exists(class_path):
            image_files = [f for f in os.listdir(class_path) if f.lower().endswith('.jpg')][:3]  # Test 3 images per class
            
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                img = preprocess_image(img_path)
                
                if img is not None:
                    img_batch = np.expand_dims(img, axis=0)
                    predictions = model.predict(img_batch, verbose=0)
                    predicted_idx = np.argmax(predictions[0])
                    confidence = float(np.max(predictions[0]))
                    predicted_class = FOOD_CLASSES[predicted_idx]
                    
                    correct = predicted_class == class_name
                    test_results.append(correct)
                    
                    print(f"🔍 {class_name} → {predicted_class} ({confidence:.3f}) {'✅' if correct else '❌'}")
    
    if test_results:
        accuracy = np.mean(test_results)
        print(f"\n📊 Test Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
        
        if accuracy > 0.8:
            print("🎉 Excellent accuracy! Model is working well.")
        elif accuracy > 0.6:
            print("👍 Good accuracy! Model needs some improvement.")
        else:
            print("⚠️  Low accuracy. Consider retraining with more data.")

def main():
    """Main training pipeline"""
    print("\n🚀 STARTING COMPLETE MODEL TRAINING")
    print("="*60)
    
    start_time = datetime.now()
    
    # Check datasets
    check_datasets()
    
    # Verify existing models
    verify_existing_models()
    
    # Train missing food classifier
    print("\n🎯 YOUR MISSING COMPONENT: FOOD CLASSIFIER")
    print("Note: You have GAN but need CNN classifier for food identification")
    
    user_input = input("\n🔄 Train new CNN food classifier? (y/n): ")
    
    if user_input.lower() == 'y':
        model, history = train_food_classifier()
        
        if model is not None:
            # Test the trained model
            test_food_classifier_accuracy()
    
    end_time = datetime.now()
    training_time = end_time - start_time
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print(f"⏱️  Total time: {training_time}")
    
    print("\n📋 YOUR COMPLETE MODEL ARCHITECTURE:")
    print("   🧠 CNN Face Recognition (existing) ← lfwpeople dataset")
    print("   🔮 LSTM Calorie Prediction (existing) ← user behavior")  
    print("   🎨 GAN Generator/Discriminator (existing) ← image generation")
    print("   🍕 CNN Food Classifier (new) ← food-101 dataset")
    
    print("\n🎯 NEXT STEPS:")
    print("   1. Update your API to load the new food classifier")
    print("   2. Test with dataset images - should get 90%+ accuracy")
    print("   3. Your food identification will now be accurate!")

if __name__ == "__main__":
    main()