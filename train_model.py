import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# ✅ Data Augmentation and Normalization
train_datagen = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1.0/255.0)

# ✅ Load Training & Validation Data
train_generator = train_datagen.flow_from_directory(
    "dataset/train",
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary"
)

val_generator = val_datagen.flow_from_directory(
    "dataset/validation",
    target_size=(150, 150),
    batch_size=32,
    class_mode="binary"
)

# ✅ CNN Model
model = models.Sequential([
    layers.Input(shape=(150, 150, 3)),  # 👈 Correct input definition
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')  # Binary classification (cat vs dog)
])

# ✅ Compile
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# ✅ Train
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)

# ✅ Save Model
model.save("dog_cat_model.h5")
print("\n🎉 Model saved as dog_cat_model.h5")
