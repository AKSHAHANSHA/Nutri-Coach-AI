#!/usr/bin/env python3
# train_all_models.py - Comprehensive training script for Nutri-Coach AI
# Trains face recognition (CNN), food classification (CNN), calorie forecasting (LSTM RNN), and image augmentation (GAN)
# Uses real datasets: LFW-People and Food-101.

# Debug startup print
print("▶▶▶ train_all_models.py starting up… ◀◀◀")
import sys; sys.stdout.flush()

import os
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (Input, Dense, Dropout, Flatten,
                                     GlobalAveragePooling2D, Conv2DTranspose,
                                     Conv2D, LeakyReLU, BatchNormalization,
                                     Reshape, Concatenate, LSTM)
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split

# Paths & settings
BASE_DATA_DIR = "/Users/Alifka_Roosseo/Desktop/Project/DL-FP2/nutri-coach-ai/data"
FACE_DATA_DIR = os.path.join(BASE_DATA_DIR, "lfwpeople")
FOOD_DATA_DIR = os.path.join(BASE_DATA_DIR, "food-101")
FOOD_IMAGE_DIR = os.path.join(FOOD_DATA_DIR, "images")
OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DATA_DIR), "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Calorie lookup
ENHANCED_FOOD_CALORIES = {
    'apple_pie': 237, 'baby_back_ribs': 350, 'baklava': 143, 'beef_carpaccio': 160,
    'beef_tartare': 130, 'beet_salad': 100, 'beignets': 190, 'bibimbap': 500,
    'bread_pudding': 210, 'breakfast_burrito': 290, 'bruschetta': 150,
    'caesar_salad': 190, 'cannoli': 160, 'caprese_salad': 250, 'carrot_cake': 400,
    'ceviche': 200, 'cheesecake': 321, 'cheese_plate': 300, 'chicken_curry': 320,
    'chicken_quesadilla': 564, 'chicken_wings': 254, 'chocolate_cake': 235,
    'chocolate_mousse': 250, 'churros': 116, 'clam_chowder': 174, 'club_sandwich': 400,
    'crab_cakes': 260, 'creme_brulee': 292, 'croque_madame': 490, 'cup_cakes': 200,
    'deviled_eggs': 64, 'donuts': 195, 'dumplings': 250, 'edamame': 189,
    'eggs_benedict': 450, 'escargots': 90, 'falafel': 57, 'filet_mignon': 500,
    'fish_and_chips': 860, 'foie_gras': 462, 'french_fries': 312, 'french_onion_soup': 190,
    'french_toast': 227, 'fried_calamari': 228, 'fried_rice': 238, 'frozen_yogurt': 240,
    'garlic_bread': 150, 'gnocchi': 220, 'greek_salad': 160, 'grilled_cheese_sandwich': 265,
    'grilled_salmon': 350, 'guacamole': 200, 'gyoza': 250, 'hamburger': 354,
    'hot_and_sour_soup': 90, 'hot_dog': 151, 'huevos_rancheros': 320, 'hummus': 166,
    'ice_cream': 207, 'lasagna': 336, 'lobster_bisque': 260, 'lobster_roll_sandwich': 300,
    'macaroni_and_cheese': 310, 'macarons': 80, 'miso_soup': 40, 'mussels': 172,
    'nachos': 300, 'omelette': 154, 'onion_rings': 411, 'oysters': 50,
    'pad_thai': 431, 'paella': 350, 'pancakes': 86, 'panna_cotta': 120,
    'peking_duck': 300, 'pho': 350, 'pizza': 266, 'pork_chop': 210,
    'poutine': 745, 'prime_rib': 420, 'pulled_pork_sandwich': 550, 'ramen': 436,
    'ravioli': 264, 'red_velvet_cake': 371, 'risotto': 238, 'samosa': 262,
    'sashimi': 200, 'scallops': 112, 'seaweed_salad': 70, 'shrimp_and_grits': 350,
    'spaghetti_bolognese': 236, 'spaghetti_carbonara': 390, 'spring_rolls': 100,
    'steak': 679, 'strawberry_shortcake': 350, 'sushi': 200, 'tacos': 226,
    'takoyaki': 360, 'tiramisu': 240, 'tuna_tartare': 150, 'waffles': 291
}

# PART 1: Face Recognition CNN

def load_face_dataset(img_size, batch_size):
    datagen = ImageDataGenerator(
        rescale=1./255, validation_split=0.2,
        rotation_range=20, width_shift_range=0.2, height_shift_range=0.2,
        shear_range=0.2, zoom_range=0.2, horizontal_flip=True, fill_mode='nearest'
    )
    train_gen = datagen.flow_from_directory(FACE_DATA_DIR, target_size=img_size,
                        batch_size=batch_size, class_mode='categorical', subset='training')
    val_gen = datagen.flow_from_directory(FACE_DATA_DIR, target_size=img_size,
                        batch_size=batch_size, class_mode='categorical', subset='validation')
    return train_gen, val_gen


def build_face_model(input_shape, num_classes):
    base = EfficientNetB0(include_top=False, weights='imagenet', input_shape=input_shape)
    for layer in base.layers[:-20]: layer.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.5)(x); x = Dense(512,'relu')(x); x = Dropout(0.3)(x)
    out = Dense(num_classes,'softmax')(x)
    model = Model(base.input, out)
    model.compile(Adam(0.001), 'categorical_crossentropy', ['accuracy'])
    return model


def train_face_recognition(epochs, batch_size, img_size):
    print('→ Training Face Recognition', flush=True)
    tg, vg = load_face_dataset(img_size, batch_size)
    m = build_face_model((*img_size,3), tg.num_classes); m.summary()
    ck = ModelCheckpoint(os.path.join(OUTPUT_DIR,'face.keras'), 'val_accuracy', save_best_only=True, verbose=1)
    es = EarlyStopping('val_accuracy', 5, True, 1)
    rl = ReduceLROnPlateau('val_loss', 0.2, 3, 1e-6, 1)
    h = m.fit(tg, epochs=epochs, validation_data=vg, callbacks=[ck,es,rl])
    plt.figure(figsize=(12,4)); plt.subplot(1,2,1);
    plt.plot(h.history['accuracy'],label='tr'); plt.plot(h.history['val_accuracy'],label='vl'); plt.title('Face Acc'); plt.legend()
    plt.subplot(1,2,2);
    plt.plot(h.history['loss'],label='tr'); plt.plot(h.history['val_loss'],label='vl'); plt.title('Face Loss'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(OUTPUT_DIR,'face.png'))
    return m

# PART 2: Food Classification CNN

def load_food_dataset(img_size, batch_size):
    d = ImageDataGenerator(1./255, validation_split=0.2,
                           rotation_range=30, width_shift_range=0.2,
                           height_shift_range=0.2, zoom_range=0.2,
                           horizontal_flip=True, fill_mode='nearest')
    tg = d.flow_from_directory(FOOD_IMAGE_DIR,target_size=img_size,
                                batch_size=batch_size,class_mode='categorical',subset='training')
    vg = d.flow_from_directory(FOOD_IMAGE_DIR,target_size=img_size,
                                batch_size=batch_size,class_mode='categorical',subset='validation')
    return tg, vg


def build_food_model(input_shape, num_classes):
    base = EfficientNetB0(include_top=False, weights='imagenet', input_shape=input_shape)
    for layer in base.layers[:-30]: layer.trainable=False
    x=GlobalAveragePooling2D()(base.output); x=Dropout(0.5)(x)
    x=Dense(512,'relu')(x); x=Dropout(0.3)(x); out=Dense(num_classes,'softmax')(x)
    m=Model(base.input,out); m.compile(Adam(0.0005),'categorical_crossentropy',['accuracy']); return m


def train_food_classification(epochs,batch_size,img_size):
    print('→ Training Food Classification',flush=True)
    tg,vg=load_food_dataset(img_size,batch_size)
    m=build_food_model((*img_size,3),tg.num_classes);m.summary()
    ck=ModelCheckpoint(os.path.join(OUTPUT_DIR,'food.keras'),'val_accuracy',save_best_only=True,verbose=1)
    es=EarlyStopping('val_accuracy',7,True,1); rl=ReduceLROnPlateau('val_loss',0.2,4,1e-6,1)
    h=m.fit(tg,epochs=epochs,validation_data=vg,callbacks=[ck,es,rl])
    plt.figure(figsize=(12,4));plt.subplot(1,2,1);
    plt.plot(h.history['accuracy'],label='tr');plt.plot(h.history['val_accuracy'],label='vl');plt.title('Food Acc');plt.legend()
    plt.subplot(1,2,2);
    plt.plot(h.history['loss'],label='tr');plt.plot(h.history['val_loss'],label='vl');plt.title('Food Loss');plt.legend();plt.tight_layout();plt.savefig(os.path.join(OUTPUT_DIR,'food.png'))
    return m

# PART 3: LSTM RNN Calorie Forecasting

def prepare_food_data_for_lstm(json_path):
    print('→ Loading LSTM JSON', json_path, flush=True)
    d=json.load(open(json_path)); cl=list(d.keys()); c2i={c:i for i,c in enumerate(cl)}; L=10
    S,T=[],[]
    for lst in d.values():
        idx=[c2i[f.split('/')[0]] for f in lst]
        for i in range(len(idx)-L): S.append(idx[i:i+L]); T.append(ENHANCED_FOOD_CALORIES[cl[idx[i+L]]])
    return np.array(S),np.array(T)


def build_lstm_model(L,F):
    m=Sequential([Input((L,F)), LSTM(64,return_sequences=True), Dropout(0.2), LSTM(64), Dropout(0.2), Dense(32,'relu'), Dense(1)])
    m.compile(Adam(0.001),'mse',['mae']); return m


def train_lstm_model(json_path,epochs=50,batch_size=32):
    print('→ Training LSTM RNN',flush=True)
    X,y=prepare_food_data_for_lstm(json_path)
    N,L=X.shape;F=len(ENHANCED_FOOD_CALORIES)
    Xoh=np.zeros((N,L,F),dtype=float)
    for i,seq in enumerate(X): Xoh[i]=tf.one_hot(seq,F)
    Xt,Xv,yt,yv=train_test_split(Xoh,y,test_size=0.2,random_state=42)
    m=build_lstm_model(L,F);m.summary()
    ck=ModelCheckpoint(os.path.join(OUTPUT_DIR,'lstm.keras'),'val_mae',save_best_only=True,verbose=1)
    es=EarlyStopping('val_mae',5,True,1); rl=ReduceLROnPlateau('val_loss',0.2,3,1e-6,1)
    h=m.fit(Xt,yt,validation_data=(Xv,yv),epochs=epochs,batch_size=batch_size,callbacks=[ck,es,rl])
    plt.figure(figsize=(12,4));plt.subplot(1,2,1);
    plt.plot(h.history['mae'],label='tr');plt.plot(h.history['val_mae'],label='vl');plt.title('LSTM MAE');plt.legend()
    plt.subplot(1,2,2);
    plt.plot(h.history['loss'],label='tr');plt.plot(h.history['val_loss'],label='vl');plt.title('LSTM Loss');plt.legend();plt.tight_layout();plt.savefig(os.path.join(OUTPUT_DIR,'lstm.png'))
    return m

# PART 4: GAN Image Augmentation

class Food101Dataset(tf.keras.utils.Sequence):
    def __init__(self,c,ci,isz,bs,aug=True):
        self.c=c;self.ci=ci;self.dir=os.path.join(FOOD_IMAGE_DIR,c);self.files=os.listdir(self.dir)
        self.isz=isz;self.bs=bs;self.aug=aug
        if aug: self.augs=tf.keras.Sequential([tf.keras.layers.RandomFlip('horizontal'),tf.keras.layers.RandomRotation(0.2),tf.keras.layers.RandomZoom(0.1)])
    def __len__(self): return len(self.files)//self.bs
    def __getitem__(self,i):
        fns=self.files[i*self.bs:(i+1)*self.bs];X=np.zeros((self.bs,*self.isz,3),dtype=float)
        for j,fn in enumerate(fns):
            img=load_img(os.path.join(self.dir,fn),target_size=self.isz);arr=img_to_array(img)/255.0
            if self.aug: arr=self.augs(tf.expand_dims(arr,0))[0]
            X[j]=arr
        return X*2-1, np.ones((self.bs,1))
    def on_epoch_end(self): np.random.shuffle(self.files)

def build_gan_generator(zd,nc):
    z=Input((zd,));lbl=Input((1,),dtype='int32')
    emb=Flatten()(tf.keras.layers.Embedding(nc,zd)(lbl))
    x=Concatenate()([z,emb]);x=Dense(7*7*256)(x);x=BatchNormalization()(x);x=LeakyReLU(0.2)(x)
    x=Reshape((7,7,256))(x)
    for f in [128,64,32]: x=Conv2DTranspose(f,(4,4),strides=(2,2),padding='same')(x);x=BatchNormalization()(x);x=LeakyReLU(0.2)(x)
    return Model([z,lbl],Conv2D(3,(3,3),padding='same',activation='tanh')(x))

def build_gan_discriminator(isz,nc):
    img=Input((*isz,3));lbl=Input((1,),dtype='int32');x=img
    for f in [32,64,128,256]: x=Conv2D(f,(3,3),strides=(2,2),padding='same')(x);x=BatchNormalization()(x);x=LeakyReLU(0.2)(x)
    x=Flatten()(x);emb=Flatten()(tf.keras.layers.Embedding(nc,50)(lbl));emb=Dense(x.shape[1])(emb)
    return Model([img,lbl],Dense(1,'sigmoid')(Concatenate()([x,emb])))

def train_gan(epochs,bs,isz,zd=100,si=20):
    print('→ Training Food GAN',flush=True)
    cls=sorted(os.listdir(FOOD_IMAGE_DIR))[:5];c2i={c:i for i,c in enumerate(cls)};d=[Food101Dataset(c,c2i[c],isz,bs) for c in cls]
    gen=build_gan_generator(zd,len(cls));disc=build_gan_discriminator(isz,len(cls));disc.trainable=False
    z,lbl=Input((zd,)),Input((1,),dtype='int32');out=disc([gen([z,lbl]),lbl]);gan=Model([z,lbl],out);gan.compile('binary_crossentropy',Adam(0.0002,0.5))
    os.makedirs(os.path.join(OUTPUT_DIR,'gan_imgs'),exist_ok=True)
    for e in range(epochs):
        dl,gl=[],[]
        for ds in d:
            for _ in range(len(ds)):
                r,_=ds[np.random.randint(len(ds))];n=np.random.normal(0,1,(bs,zd));L=np.full((bs,1),ds.ci)
                f=gen.predict([n,L],verbose=0)
                dr=disc.train_on_batch([r,L],np.ones((bs,1)));df=disc.train_on_batch([f,L],np.zeros((bs,1)))
                dl.append(0.5*(dr[0]+df[0]));gl.append(gan.train_on_batch([n,L],np.ones((bs,1))))
        if e%10==0:print(f'E{e}/{epochs} D{np.mean(dl):.4f} G{np.mean(gl):.4f}')
        if e%si==0:
            fig,axs=plt.subplots(2,len(cls),figsize=(len(cls)*2,4))
            for i,cname in enumerate(cls):
                for j in range(2):
                    noise=np.random.normal(0,1,(1,zd));lbl_a=np.array([[c2i[cname]]])
                    img=gen.predict([noise,lbl_a],verbose=0)[0];disp=0.5*img+0.5;axs[j,i].imshow(disp);axs[j,i].axis('off')
            fig.savefig(os.path.join(OUTPUT_DIR,f'gan_imgs/epoch_{e}.png'));plt.close(fig)
    gen.save(os.path.join(OUTPUT_DIR,'gan_gen.keras'));disc.save(os.path.join(OUTPUT_DIR,'gan_disc.keras'))
    print('→ GAN models saved',flush=True)

# MAIN
def main():
    print('→ Entered main()',flush=True)
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['cnn','food','lstm','gan','all'],required=True)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch_size',type=int,default=32)
    p.add_argument('--img_size',type=int,default=128)
    args=p.parse_args();print(f'→ Parsed: {args}',flush=True)
    sz=(args.img_size,args.img_size)
    if args.model in ('cnn','all'):train_face_recognition(args.epochs,args.batch_size,sz)
    if args.model in ('food','all'):train_food_classification(args.epochs,args.batch_size,sz)
    if args.model in ('lstm','all'):train_lstm_model(os.path.join(FOOD_DATA_DIR,'train.json'),args.epochs,args.batch_size)
    if args.model in ('gan','all'):train_gan(args.epochs,args.batch_size,sz)

if __name__=='__main__':main()
