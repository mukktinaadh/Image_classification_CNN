import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Enable Metal GPU acceleration on M3/M4
print("GPU Available:", len(tf.config.list_physical_devices('GPU')) > 0)

class ImageClassifier:
    def __init__(self, img_size=128, num_classes=5):
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None

    def generate_synthetic_images(self, samples_per_class=200):
        """Generate synthetic image data for demonstration"""
        print("\n🖼️  Generating synthetic image dataset...")

        X = []
        y = []

        for class_id in range(self.num_classes):
            for _ in range(samples_per_class):
                # Create synthetic images with class-specific patterns
                img = np.random.rand(self.img_size, self.img_size, 3)

                # Add class-specific patterns
                if class_id == 0:  # Red-dominant
                    img[:, :, 0] += 0.5
                elif class_id == 1:  # Green-dominant
                    img[:, :, 1] += 0.5
                elif class_id == 2:  # Blue-dominant
                    img[:, :, 2] += 0.5
                elif class_id == 3:  # Yellow (Red + Green)
                    img[:, :, 0] += 0.3
                    img[:, :, 1] += 0.3
                else:  # Purple (Red + Blue)
                    img[:, :, 0] += 0.3
                    img[:, :, 2] += 0.3

                # Normalize
                img = np.clip(img, 0, 1)

                X.append(img)
                y.append(class_id)

        X = np.array(X)
        y = np.array(y)

        print(f"✓ Generated {len(X)} images across {self.num_classes} classes")
        return X, y

    def build_custom_cnn(self):
        """Build custom CNN architecture"""
        model = keras.Sequential([
            layers.Input(shape=(self.img_size, self.img_size, 3)),

            # Conv Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Conv Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Conv Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def build_transfer_learning_model(self):
        """Build model using transfer learning with MobileNetV2"""
        base_model = MobileNetV2(
            input_shape=(self.img_size, self.img_size, 3),
            include_top=False,
            weights=None  # Random initialization for synthetic data
        )

        base_model.trainable = False

        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        return model

    def train_model(self, X_train, y_train, X_val, y_val, epochs=10):
        """Train the model"""
        print("\n🤖 Building and training Custom CNN...")

        self.model = self.build_custom_cnn()

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )

        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6
        )

        # Train
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )

        return history

    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n📊 Evaluating model...")

        y_pred = np.argmax(self.model.predict(X_test, verbose=0), axis=1)

        print("\n" + "="*60)
        print("Classification Report")
        print("="*60)
        print(classification_report(y_test, y_pred, 
                                   target_names=[f'Class {i}' for i in range(self.num_classes)]))

        return y_pred

    def plot_training_history(self, history):
        """Plot training history"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy
        axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Loss
        axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        axes[1].set_title('Model Loss', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("\n✓ Training history plot saved")
        plt.show()

    def plot_confusion_matrix(self, y_test, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=[f'C{i}' for i in range(self.num_classes)],
                   yticklabels=[f'C{i}' for i in range(self.num_classes)])
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrix saved")
        plt.show()

    def run_pipeline(self):
        """Execute full pipeline"""
        print("\n" + "="*60)
        print("Image Classification Pipeline")
        print("="*60)

        # Generate data
        X, y = self.generate_synthetic_images(samples_per_class=200)

        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

        print(f"\n✓ Training samples: {len(X_train)}")
        print(f"✓ Validation samples: {len(X_val)}")
        print(f"✓ Test samples: {len(X_test)}")

        # Train model
        history = self.train_model(X_train, y_train, X_val, y_val, epochs=15)

        # Evaluate
        y_pred = self.evaluate_model(X_test, y_test)

        # Visualizations
        print("\n📈 Generating visualizations...")
        self.plot_training_history(history)
        self.plot_confusion_matrix(y_test, y_pred)

        # Save model
        self.model.save('image_classifier_model.h5')
        print("\n✓ Model saved as 'image_classifier_model.h5'")

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    classifier = ImageClassifier(img_size=128, num_classes=5)
    classifier.run_pipeline()
