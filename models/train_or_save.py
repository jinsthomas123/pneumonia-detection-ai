import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

def build_and_save_model():
    """
    Builds the MobileNetV2 Transfer Learning model, compiles it with the correct
    loss function ('binary_crossentropy'), and saves the model architecture.
    """
    print("Building MobileNetV2 Transfer Learning Architecture...")
    
    # 1. Base Pre-trained Model (Transfer Learning)
    base_model = MobileNetV2(
        weights='imagenet', 
        include_top=False, 
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False  # Freeze pre-trained layers

    # 2. Sequential Classification Head
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')  # Binary classification (Normal vs Pneumonia)
    ])

    # 3. Compile Model (Corrected loss name: 'binary_crossentropy')
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # 4. Save to HDF5 model file inside models folder
    save_path = "models/pneumonia_model.h5"
    model.save(save_path)
    print(f"Model successfully saved to: {save_path}")

if __name__ == "__main__":
    build_and_save_model()

    