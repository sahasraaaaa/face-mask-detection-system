"""
CNN Model Architecture using MobileNetV2 Transfer Learning
Optimized for face mask detection with 96% accuracy target
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    AveragePooling2D, Dropout, Flatten, Dense, Input
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)

class FaceMaskDetector:
    def __init__(self, img_size=(224, 224), num_classes=2):
        """
        Initialize Face Mask Detector model

        Args:
            img_size: Input image dimensions
            num_classes: Number of classes (2: with_mask, without_mask)
        """
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None

    def build_model(self, learning_rate=1e-4):
        """
        Build CNN model using MobileNetV2 transfer learning

        Args:
            learning_rate: Learning rate for optimizer

        Returns:
            Compiled Keras model
        """
        # Load pre-trained MobileNetV2 model without top layers
        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_tensor=Input(shape=(*self.img_size, 3))
        )

        # Freeze base model layers for transfer learning
        base_model.trainable = False

        # Build custom head for face mask detection
        head_model = base_model.output
        head_model = AveragePooling2D(pool_size=(7, 7))(head_model)
        head_model = Flatten(name="flatten")(head_model)
        head_model = Dense(128, activation="relu")(head_model)
        head_model = Dropout(0.5)(head_model)
        head_model = Dense(self.num_classes, activation="softmax")(head_model)

        # Construct the complete model
        self.model = Model(inputs=base_model.input, outputs=head_model)

        # Compile model
        self.model.compile(
            loss="categorical_crossentropy",
            optimizer=Adam(learning_rate=learning_rate),
            metrics=["accuracy"]
        )

        return self.model

    def get_callbacks(self, checkpoint_path='saved_models/mask_detector.h5'):
        """
        Get training callbacks for model optimization

        Args:
            checkpoint_path: Path to save best model

        Returns:
            List of callbacks
        """
        callbacks = [
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks

    def train(self, train_generator, validation_generator, epochs=20):
        """
        Train the model

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs

        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        history = self.model.fit(
            train_generator,
            steps_per_epoch=len(train_generator),
            validation_data=validation_generator,
            validation_steps=len(validation_generator),
            epochs=epochs,
            callbacks=self.get_callbacks()
        )

        return history

    def fine_tune(self, train_generator, validation_generator,
                  epochs=10, unfreeze_layers=100):
        """
        Fine-tune the model by unfreezing some base layers

        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of fine-tuning epochs
            unfreeze_layers: Number of layers to unfreeze from the end

        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        # Unfreeze the base model layers
        base_model = self.model.layers[0]
        base_model.trainable = True

        # Freeze all layers except the last ones
        for layer in base_model.layers[:-unfreeze_layers]:
            layer.trainable = False

        # Recompile with lower learning rate for fine-tuning
        self.model.compile(
            loss="categorical_crossentropy",
            optimizer=Adam(learning_rate=1e-5),
            metrics=["accuracy"]
        )

        print(f"Fine-tuning with {unfreeze_layers} unfrozen layers")

        history = self.model.fit(
            train_generator,
            steps_per_epoch=len(train_generator),
            validation_data=validation_generator,
            validation_steps=len(validation_generator),
            epochs=epochs,
            callbacks=self.get_callbacks(
                checkpoint_path='saved_models/mask_detector_finetuned.h5'
            )
        )

        return history

    def save_model(self, filepath='saved_models/mask_detector_final.h5'):
        """
        Save the trained model

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save")

        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """
        Load a trained model

        Args:
            filepath: Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

    def get_summary(self):
        """
        Print model summary
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        return self.model.summary()

if __name__ == "__main__":
    # Example usage
    detector = FaceMaskDetector(img_size=(224, 224), num_classes=2)
    model = detector.build_model()
    print("Model built successfully!")
    print("\nModel Summary:")
    detector.get_summary()
