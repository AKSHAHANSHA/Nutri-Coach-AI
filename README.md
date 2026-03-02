# Nutri-Coach AI

> **Project Description (300 chars):**
> Nutri-Coach AI is a deep learning nutrition platform combining EfficientNet B0 (101-class food recognition), LSTM (calorie budget forecasting), CNN (face-based authentication via LFW), and a conditional GAN (food image synthesis), served via Flask/FastAPI with a Next.js dashboard and React Native mobile app.

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Deep Learning Models](#3-deep-learning-models)
   - 3.1 [EfficientNetB0 — Food Recognition CNN](#31-efficientnetb0--food-recognition-cnn)
   - 3.2 [Custom CNN — Face Recognition](#32-custom-cnn--face-recognition)
   - 3.3 [LSTM — Calorie Budget Forecaster](#33-lstm--calorie-budget-forecaster)
   - 3.4 [Conditional GAN — Food Image Synthesis](#34-conditional-gan--food-image-synthesis)
4. [Datasets](#4-datasets)
5. [Training Pipeline](#5-training-pipeline)
6. [Backend API](#6-backend-api)
7. [Web Frontend](#7-web-frontend)
8. [Mobile App](#8-mobile-app)
9. [End-to-End User Workflow](#9-end-to-end-user-workflow)
10. [Project Structure](#10-project-structure)
11. [Tech Stack](#11-tech-stack)
12. [Setup & Running Locally](#12-setup--running-locally)
13. [Docker Deployment](#13-docker-deployment)
14. [Environment Variables](#14-environment-variables)
15. [API Reference](#15-api-reference)

---

## 1. Overview

Nutri-Coach AI is a personal health management and real-time food guidance platform built on four custom-trained deep learning models. The system allows users to:

- **Authenticate** instantly using face recognition (no passwords)
- **Photograph** a meal and receive instant food classification across 101 food categories
- **Track** daily calorie intake against a personalized LSTM-predicted budget
- **Generate** synthetic food images via a class-conditional GAN
- **Receive** actionable, context-aware nutrition recommendations

The platform runs as a Python backend (Flask or FastAPI), a Next.js 14 web dashboard, and an Expo React Native mobile app — all connected through a REST API.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENTS                                  │
│  ┌──────────────────────┐    ┌──────────────────────────────┐   │
│  │  Web App (Next.js)   │    │  Mobile App (Expo / RN)      │   │
│  │  localhost:3000      │    │  iOS / Android               │   │
│  └──────────┬───────────┘    └──────────────┬───────────────┘   │
└─────────────┼─────────────────────────────  ┼ ──────────────────┘
              │  HTTP/REST (JSON + Base64)     │
              ▼                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        BACKEND                                   │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  Flask API Server (api_server.py)  ← port 5001             │ │
│  │  ─────────────────────────────────────────────────────     │ │
│  │  POST /api/analyze_food                                    │ │
│  │  POST /api/recognize_face                                  │ │
│  │  GET  /api/health                                          │ │
│  └────────────────────────────────────────────────────────────┘ │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │  FastAPI Server (app/main.py)      ← port 8000             │ │
│  │  ─────────────────────────────────────────────────────     │ │
│  │  /auth   /face   /meal   /dashboard   /models              │ │
│  └────────────────────────────────────────────────────────────┘ │
└───────────────────────────┬─────────────────────────────────────┘
                            │  loads .h5 files at startup
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     DEEP LEARNING MODELS                         │
│                                                                  │
│  ┌──────────────────┐  ┌───────────────────┐                    │
│  │ EfficientNetB0   │  │  Custom CNN        │                    │
│  │ Food Classifier  │  │  Face Recognition  │                    │
│  │ (101 classes)    │  │  (LFW dataset)     │                    │
│  └──────────────────┘  └───────────────────┘                    │
│  ┌──────────────────┐  ┌───────────────────┐                    │
│  │  LSTM            │  │  Conditional GAN   │                    │
│  │  Calorie         │  │  Generator +       │                    │
│  │  Forecaster      │  │  Discriminator     │                    │
│  └──────────────────┘  └───────────────────┘                    │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│  Supabase (PostgreSQL)  ← user profiles, meal logs, history     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Deep Learning Models

### 3.1 EfficientNetB0 — Food Recognition CNN

**File:** `training/train_cnn_food.py`
**Saved model:** `models/efficientnet_food_recognition.h5` (best checkpoint) and `models/efficientnet_food_recognition_final.h5`

**Architecture:**
- Base: EfficientNetB0 pre-trained on ImageNet (`include_top=False`)
- Transfer learning strategy: all layers frozen **except the last 20** (last 2 EfficientNet blocks)
- Custom head:
  ```
  EfficientNetB0 (frozen base)
       ↓
  GlobalAveragePooling2D
       ↓
  Dropout(0.2)
       ↓
  Dense(128, relu)
       ↓
  Dropout(0.2)
       ↓
  Dense(101, softmax)   ← 101 Food-101 classes
  ```
- Input: `(224, 224, 3)`, normalized to `[0, 1]`
- Loss: `CategoricalCrossentropy(label_smoothing=0.1)`
- Optimizer: `Adam(lr=0.001)`
- Metrics: `accuracy`, `top3_accuracy`

**Data augmentation (applied during training):**
- Random horizontal flip
- Random rotation ±20°
- Random zoom ±10%

**Callbacks:** `ModelCheckpoint`, `EarlyStopping(patience=5)`, `ReduceLROnPlateau(factor=0.2, patience=3)`

**Alternative scratch CNN (train_models.py):**
A custom VGG-style CNN was also built as a baseline:
```
Input (224×224×3)
  → Conv Block 1: Conv2D(64) × 2 → MaxPool → BN → Dropout(0.25)
  → Conv Block 2: Conv2D(128) × 2 → MaxPool → BN → Dropout(0.25)
  → Conv Block 3: Conv2D(256) × 3 → MaxPool → BN → Dropout(0.25)
  → Conv Block 4: Conv2D(512) × 3 → MaxPool → BN → Dropout(0.25)
  → GlobalAveragePooling2D
  → Dense(1024, relu) → BN → Dropout(0.5)
  → Dense(512, relu) → BN → Dropout(0.3)
  → Dense(101, softmax)
```

---

### 3.2 Custom CNN — Face Recognition

**File:** `training/` (trained separately)
**Saved model:** `models/face_recognition_model.h5`
**Dataset:** LFW (Labeled Faces in the Wild) — `data/lfwpeople/`

The face recognition CNN authenticates users by mapping a face image to a known user identity. It is loaded at server startup and used in the `/api/recognize_face` and `/face` endpoints.

- Input: `(224, 224, 3)` face image (base64 decoded, resized)
- Output: Identity confidence score + matched user profile
- Preprocessing: BGR → RGB conversion, resize to target, normalize to `[0, 1]`

---

### 3.3 LSTM — Calorie Budget Forecaster

**File:** `training/train_lstm_calorie.py`
**Saved model:** `models/lstm_calorie_forecaster.h5`

**Purpose:** Given a user's last 14 days of calorie intake, weight, and over/under flag, predict the recommended calorie budget for the next day.

**Input sequence construction:**
- Window length: 14 consecutive days per user
- Features per day: `[calories_consumed, weight, over_under_flag]`
- `over_under_flag`: 0 = under (<1800 kcal), 1 = on target (1800–2200), 2 = over (>2200)
- Shape: `(batch, 14, 3)`

**Architecture:**
```
Input: (14, 3)
  → LSTM(64, return_sequences=True)
  → Dropout(0.2)
  → LSTM(64)
  → Dropout(0.2)
  → Dense(1)    ← next-day calorie budget (regression)
```

- Loss: `MSE`
- Optimizer: `Adam(lr=0.001)`
- Metric: `MAE`
- Training: 80/20 train/val split, up to 50 epochs

---

### 3.4 Conditional GAN — Food Image Synthesis

**File:** `training/train_gan_food.py`
**Saved models:** `models/gan_generator.h5`, `models/gan_discriminator.h5`

A class-conditional GAN that generates food images conditioned on a food category label. The label embedding is concatenated with the latent vector for the generator and combined with image features for the discriminator.

**Generator:**
```
Input: latent_vector (128,) + label (1,)
  → label → Dense(128) [embedding]
  → Concatenate([latent, label_embed])   shape: (256,)
  → Dense(7 × 7 × 256) → BN → LeakyReLU → Reshape(7,7,256)
  → Conv2DTranspose(128, 4×4, stride=2) → BN → LeakyReLU  → (14,14,128)
  → Conv2DTranspose(64,  4×4, stride=2) → BN → LeakyReLU  → (28,28,64)
  → Conv2DTranspose(32,  4×4, stride=2) → BN → LeakyReLU  → (56,56,32)
  → Conv2D(3, 3×3, tanh)                                  → (56,56,3)
```

**Discriminator (PatchGAN-style):**
```
Input: image (56,56,3) + label (1,)
  → Conv2D(32,  4×4, stride=2) → LeakyReLU
  → Conv2D(64,  4×4, stride=2) → BN → LeakyReLU
  → Conv2D(128, 4×4, stride=2) → BN → LeakyReLU
  → Conv2D(256, 4×4, stride=2) → BN → LeakyReLU
  → Flatten
  → label → Dense(H×W) [spatial embedding] → Concatenate
  → Dense(1, sigmoid)
```

- Generator loss: `binary_crossentropy` (fool discriminator)
- Discriminator optimizer: `Adam(lr=0.0002, beta_1=0.5)`
- Latent dim: 128, output resolution: 56×56

---

## 4. Datasets

| Dataset | Location | Size | Use |
|---------|----------|------|-----|
| Food-101 | `data/food-101/images/` | 101 classes × ~1,000 images | CNN food classifier training |
| LFW People | `data/lfwpeople/` | Multi-subject face images | Face recognition model training |
| Nutrition time-series | CSV (external) | Per-user daily logs | LSTM calorie forecaster training |

**Food-101 classes (101 total):** apple_pie, baby_back_ribs, baklava, beef_carpaccio, beef_tartare, beet_salad, beignets, bibimbap, bread_pudding, breakfast_burrito, bruschetta, caesar_salad, cannoli, caprese_salad, carrot_cake, ceviche, cheese_plate, cheesecake, chicken_curry, chicken_quesadilla, chicken_wings, chocolate_cake, chocolate_mousse, churros, clam_chowder, club_sandwich, crab_cakes, creme_brulee, croque_madame, cup_cakes, deviled_eggs, donuts, dumplings, edamame, eggs_benedict, escargots, falafel, filet_mignon, fish_and_chips, foie_gras, french_fries, french_onion_soup, french_toast, fried_calamari, fried_rice, frozen_yogurt, garlic_bread, gnocchi, greek_salad, grilled_cheese_sandwich, grilled_salmon, guacamole, gyoza, hamburger, hot_and_sour_soup, hot_dog, huevos_rancheros, hummus, ice_cream, lasagna, lobster_bisque, lobster_roll_sandwich, macaroni_and_cheese, macarons, miso_soup, mussels, nachos, omelette, onion_rings, oysters, pad_thai, paella, pancakes, panna_cotta, peking_duck, pho, pizza, pork_chop, poutine, prime_rib, pulled_pork_sandwich, ramen, ravioli, red_velvet_cake, risotto, samosa, sashimi, scallops, seaweed_salad, shrimp_and_grits, spaghetti_bolognese, spaghetti_carbonara, spring_rolls, steak, strawberry_shortcake, sushi, tacos, takoyaki, tiramisu, tuna_tartare, waffles

**Calorie database:** A hardcoded lookup of ~101 food entries (kcal per serving) is embedded in the backend as `ENHANCED_FOOD_CALORIES`, used immediately after classification when the ML model cannot determine exact portion weight.

---

## 5. Training Pipeline

### 5.1 Train the Food Recognition CNN (EfficientNetB0)

```bash
python training/train_cnn_food.py \
  --data_dir data/food-101 \
  --output_dir models \
  --batch_size 32 \
  --epochs 30
```

To resume from a checkpoint:
```bash
python training/train_cnn_food.py \
  --data_dir data/food-101 \
  --output_dir models \
  --epochs 30 \
  --resume models/efficientnet_food_recognition.h5
```

The script automatically creates an 80/20 train/val split from `data/food-101/images/` using `tf.keras.preprocessing.image_dataset_from_directory`.

### 5.2 Train the LSTM Calorie Forecaster

```bash
python training/train_lstm_calorie.py \
  --data_path /path/to/nutrition_data.csv \
  --output_dir models \
  --batch_size 32 \
  --epochs 50
```

Required CSV columns: `user_id`, `date`, `calories_consumed`, `weight`.
Minimum 15 days of data per user to form valid sequences.

### 5.3 Train the Conditional GAN

```bash
python training/train_gan_food.py \
  --data_dir data/food-101 \
  --output_dir models \
  --batch_size 32 \
  --epochs 100 \
  --latent_dim 128
```

### 5.4 All-in-one training script

```bash
python train_models.py
```

This interactive script checks for existing models, verifies datasets, and optionally trains a scratch VGG-style CNN food classifier in addition to verifying existing `.h5` model files.

---

## 6. Backend API

The project ships with **two backend server implementations** that can be run independently:

### 6.1 Flask Server (development / demo)

**File:** `backend/api_server.py`
**Port:** 5001
**Run:** `python backend/api_server.py`

Loads all four `.h5` models on startup via a safe multi-attempt loader (`_safe_load_model`) that handles Keras 2/3 compatibility. Gracefully falls back to heuristic predictions if any model fails to load.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Returns server status and model load state |
| `/api/analyze_food` | POST | Classifies food image, returns calories + nutrition facts + recommendation |
| `/api/recognize_face` | POST | Authenticates user via face image |

### 6.2 FastAPI Server (production)

**File:** `backend/app/main.py`
**Port:** 8000 (via Uvicorn)
**Run:** `uvicorn app.main:app --host 0.0.0.0 --port 8000`

Modular router architecture with Pydantic response models:

| Router prefix | File | Responsibility |
|---------------|------|----------------|
| `/auth` | `app/api/auth.py` | User authentication |
| `/face` | `app/api/face.py` | Face recognition endpoint |
| `/meal` | `app/api/meal.py` | Meal analysis (image/video upload) |
| `/dashboard` | `app/api/dashboard.py` | Dashboard stats and calorie data |
| `/models` | `app/api/models.py` | Model metadata / health |

The `/meal/analyze` endpoint accepts multipart form data with an optional `image` or `video` file, `portion_size` (float), and `user_id`. It returns a `MealAnalysisResponse` with food classification, nutrition facts, and dietary advice.

### 6.3 CORS Configuration

Both servers allow requests from `http://localhost:3000` and `http://localhost:3001` in development. Update the origins list for production deployment.

---

## 7. Web Frontend

**Location:** `web/`
**Framework:** Next.js 14 (App Router) with TypeScript 5 and Tailwind CSS 3
**Run:** `cd web && npm run dev`
**URL:** `http://localhost:3000`

### Pages

| Route | File | Description |
|-------|------|-------------|
| `/` | `app/page.tsx` | Face recognition login → post-login dashboard |
| `/analyze` | `app/analyze/page.tsx` | Real-time food photo analysis |

### Login & Dashboard flow (`app/page.tsx`)

1. User is shown a face recognition login screen
2. They click "Use Camera" or "Upload Photo" — the image is read as base64 via `FileReader`
3. The base64 image is `POST`-ed to `http://localhost:5001/api/recognize_face`
4. On success, the user's name, age, and weight are extracted from the API response
5. The component transitions to a dashboard view showing:
   - Today's calorie count vs. daily target (progress bar)
   - Step count for the day
   - Overall health score
   - Quick action buttons: Analyze New Food, View Reports, Set Goals

### Food Analysis page (`app/analyze/page.tsx`)

1. User captures a photo via `getUserMedia` or uploads a file
2. Image is `POST`-ed to `http://localhost:5001/api/analyze_food` with user context
3. Results displayed in real-time:
   - Identified food name + confidence percentage
   - Calorie count per serving
   - Detailed macro/micro nutrient breakdown (protein, carbs, fat, fiber, sodium, sugar)
   - Health score (1–100)
   - Go/No-go recommendation with reasoning

### API Client (`web/api/client.js`)

A singleton `NutriCoachAPI` class wraps all backend calls:

```js
apiClient.recognizeFace(base64Image)       // → user profile
apiClient.analyzeFood(base64Image, user)   // → nutrition analysis
apiClient.predictCalories(history, user)   // → LSTM-predicted budget
apiClient.generateFoodImage(foodType)      // → GAN-generated image
```

Also exports a `useAPI()` React hook that manages `loading` and `error` state for any API call.

---

## 8. Mobile App

**Location:** `mobile/`
**Framework:** React Native 0.72.6 with Expo SDK 49
**Run:** `cd mobile && expo start`

### Navigation structure

```
NavigationContainer
  └── Stack.Navigator
        ├── Login Screen       ← face auth entry point
        └── Main (Tab Navigator)
              ├── Dashboard Tab   ← calorie stats & overview
              ├── Analyze Tab     ← food photo analysis
              └── Profile Tab     ← user settings & history
```

### Key Expo modules

| Module | Purpose |
|--------|---------|
| `expo-camera` | Live camera feed for food/face capture |
| `expo-av` | Video capture for real-time food scanning |
| `expo-media-library` | Save / retrieve images from device gallery |

---

## 9. End-to-End User Workflow

```
User opens app
       │
       ▼
[Face Recognition Login]
  → Camera / Upload photo
  → POST /api/recognize_face
  → CNN model maps face to user profile
  → Load user preferences, weight, daily goal
       │
       ▼
[Dashboard]
  → LSTM-predicted calorie budget displayed
  → Today's intake tracked
  → Health score shown
       │
       ▼ (clicks "Analyze Food")
[Food Analysis]
  → Camera live view OR file upload
  → Image base64-encoded in browser
  → POST /api/analyze_food  { image: base64, user: { weight, todayCalories } }
       │
       ▼
[Backend Processing]
  1. Decode base64 → PIL Image → resize to 224×224 → normalize [0,1]
  2. EfficientNetB0 forward pass → softmax over 101 classes
  3. argmax → food class name (e.g. "grilled_salmon")
  4. Calorie lookup from ENHANCED_FOOD_CALORIES
  5. Macro breakdown estimated via food-type ratios
  6. Health score computed (base 75, adjusted for calories, sodium, sugar, protein, fiber)
  7. Remaining daily budget checked: target = weight × 24 × 1.4 (BMR × activity)
  8. Recommendation: "canConsume", reason, suggestion returned
       │
       ▼
[Result Display]
  → Food name + confidence
  → Calorie count
  → Nutrition facts grid
  → Health score badge (green/yellow/red)
  → Personalized text advice
  → "Add to Meal Log" button
```

---

## 10. Project Structure

```
nutri-coach-ai/
│
├── README.md
├── requirements.txt             ← root Python deps (TF, numpy, sklearn, etc.)
├── train_models.py              ← interactive all-in-one training launcher
├── docker-compose.yml           ← backend container orchestration
├── env.local                    ← frontend environment variable template
│
├── data/
│   ├── food-101/
│   │   ├── images/              ← 101 class folders, each with ~1,000 JPEGs
│   │   ├── meta/                ← train.json / test.json class split files
│   │   └── train.json
│   └── lfwpeople/               ← Labeled Faces in the Wild (per-person folders)
│
├── models/                      ← trained .h5 model files (output of training)
│   ├── efficientnet_food_recognition.h5       ← best EfficientNet checkpoint
│   ├── efficientnet_food_recognition_final.h5 ← final epoch save
│   ├── face_recognition_model.h5
│   ├── lstm_calorie_forecaster.h5
│   ├── gan_generator.h5
│   ├── gan_discriminator.h5
│   ├── cnn_training_history.png               ← training curve plot
│   └── gan_images/                            ← GAN sample outputs
│
├── training/                    ← standalone training scripts
│   ├── train_cnn_food.py        ← EfficientNetB0 fine-tuning on Food-101
│   ├── train_lstm_calorie.py    ← LSTM sequence regression
│   ├── train_gan_food.py        ← Conditional GAN training
│   ├── train_all_models.py      ← orchestration helper
│   └── notebooks/               ← Jupyter exploration notebooks
│
├── backend/
│   ├── Dockerfile               ← Python 3.9-slim, installs deps, runs uvicorn
│   ├── requirements.txt         ← FastAPI, Flask, TF, OpenCV, Supabase, etc.
│   ├── api_server.py            ← Flask dev server (port 5001)
│   └── app/
│       ├── main.py              ← FastAPI app, CORS, router registration
│       └── api/
│           ├── auth.py          ← /auth router
│           ├── face.py          ← /face router
│           ├── meal.py          ← /meal/analyze endpoint (image + video)
│           ├── dashboard.py     ← /dashboard router
│           └── models.py        ← /models router
│
├── web/                         ← Next.js 14 web application
│   ├── package.json
│   ├── next.config.js
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   ├── api/
│   │   └── client.js            ← NutriCoachAPI singleton + useAPI() hook
│   └── app/
│       ├── layout.tsx
│       ├── page.tsx             ← Login + Dashboard
│       ├── globals.css
│       └── analyze/
│           └── page.tsx         ← Food Analysis page
│
└── mobile/                      ← Expo React Native app
    ├── App.tsx                  ← Navigation container, Tab + Stack setup
    ├── package.json
    ├── app.json
    └── screens/                 ← (screen components)
```

---

## 11. Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| DL Framework | TensorFlow / Keras | 2.16.2 |
| Food CNN base | EfficientNetB0 (ImageNet) | via TF |
| Face CNN | Custom VGG-style | — |
| Time-series | LSTM (2 layers) | — |
| Generative | Conditional GAN | — |
| Backend (dev) | Flask + Flask-CORS | 2.3.3 |
| Backend (prod) | FastAPI + Uvicorn | 0.95.0 / 0.21.1 |
| Auth middleware | python-jose, passlib | 3.3.0 / 1.7.4 |
| Database | Supabase (PostgreSQL) | 1.0.3 |
| Computer Vision | OpenCV, Pillow | 4.9.0 / 9.5.0 |
| ONNX runtime | onnxruntime | 1.17.3 |
| Web framework | Next.js 14 (App Router) | 14.0.4 |
| Web language | TypeScript | 5.3.2 |
| Styling | Tailwind CSS | 3.3.6 |
| UI icons | lucide-react | 0.294.0 |
| Mobile framework | React Native + Expo | 0.72.6 / SDK 49 |
| Mobile camera | expo-camera, expo-av | 13.4.4 / 13.4.1 |
| Navigation | React Navigation | 6.x |
| Containerization | Docker + Docker Compose | — |
| Data processing | NumPy, Pandas, scikit-learn | 1.26.4 / 2.0.2 / 1.2.2 |

---

## 12. Setup & Running Locally

### Prerequisites

- Python 3.9+
- Node.js 18+
- Expo CLI (`npm install -g expo-cli`)
- Food-101 dataset downloaded to `data/food-101/`
- LFW dataset downloaded to `data/lfwpeople/`

### 1. Python environment

```bash
# From project root
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

### 2. Train (or use pre-trained) models

```bash
# If models/ already contains .h5 files, skip training

# Train food classifier
python training/train_cnn_food.py --data_dir data/food-101 --output_dir models

# Train LSTM
python training/train_lstm_calorie.py --data_path /path/to/nutrition.csv --output_dir models
```

### 3. Start the backend

```bash
# Option A: Flask (simpler, port 5001)
python backend/api_server.py

# Option B: FastAPI (production-ready, port 8000)
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Start the web app

```bash
cd web
npm install
npm run dev
# Open http://localhost:3000
```

### 5. Start the mobile app

```bash
cd mobile
npm install
expo start
# Scan QR code with Expo Go app or press 'a' for Android / 'i' for iOS
```

---

## 13. Docker Deployment

The backend can be containerised with the provided `Dockerfile` and `docker-compose.yml`.

```bash
# Build and start
docker-compose up --build

# Backend accessible at http://localhost:8000
```

The Docker Compose service:
- Builds from `./backend`
- Mounts `./models` into the container at `/app/models`
- Exposes port 8000
- Reads `SUPABASE_URL` and `SUPABASE_KEY` from environment

---

## 14. Environment Variables

Create a `.env` file in `backend/` and a `.env.local` file in `web/` before running:

**`backend/.env`**
```
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-supabase-anon-key
```

**`web/.env.local`**
```
NEXT_PUBLIC_APP_URL=http://localhost:3000
NEXT_PUBLIC_API_URL=http://localhost:5001/api
```

> **Security:** Never commit API keys or secrets to version control. Add `.env` and `.env.local` to `.gitignore`.

---

## 15. API Reference

### `GET /api/health`
Returns server health and model load status.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-01-01T12:00:00",
  "models_loaded": {
    "face_recognition": true,
    "lstm_forecaster": true,
    "gan_generator": true,
    "food_classifier": true
  },
  "food_classes_count": 101,
  "api_version": "2.0"
}
```

---

### `POST /api/analyze_food`
Classifies food in an image and returns nutrition data with a recommendation.

**Request body:**
```json
{
  "image": "data:image/jpeg;base64,...",
  "user": {
    "weight": 70,
    "todayCalories": 1420
  }
}
```

**Response:**
```json
{
  "foodName": "Grilled Salmon",
  "confidence": 0.943,
  "calories": 420,
  "nutritionFacts": {
    "protein": 42,
    "carbs": 5,
    "fat": 18,
    "fiber": 1,
    "sodium": 380,
    "sugar": 0
  },
  "recommendation": {
    "canConsume": true,
    "reason": "Excellent choice! This food is nutritious and fits your daily goals perfectly.",
    "suggestion": "This food provides great nutritional value. Enjoy it as part of your balanced diet.",
    "healthScore": 88
  }
}
```

---

### `POST /api/recognize_face`
Authenticates a user from a face image.

**Request body:**
```json
{
  "image": "data:image/jpeg;base64,..."
}
```

**Response:**
```json
{
  "success": true,
  "user": {
    "id": "user_123",
    "name": "Alex Johnson",
    "age": 28,
    "weight": 70,
    "height": 175,
    "confidence": 0.95
  }
}
```

---

### `POST /meal/analyze` (FastAPI)
Multipart form endpoint. Accepts either image or video file.

**Form fields:** `user_id` (str), `portion_size` (float, default 1.0), `image` (file, optional), `video` (file, optional)

**Response schema:** `MealAnalysisResponse`
```json
{
  "food": "pizza",
  "confidence": 0.95,
  "nutrition": {
    "calories": 285.0,
    "protein": 12.0,
    "carbs": 36.0,
    "fat": 10.0
  },
  "advice": "LIMIT: This pizza contains more than half your daily calorie budget"
}
```
