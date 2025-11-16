# train_recycle.py
# Usage (from project root):
#   python train_recycle.py --data_dir "C:\Users\dell\Desktop\WEEK-6-AI-ASSIGMENT\edge_ai_dataset\Recyclable\Recyclable" --output_dir ./model_out --epochs 12 --batch 16

import os, json, argparse
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def build_model(input_shape=(224,224,3), num_classes=4):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape, alpha=0.35)
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=base.input, outputs=outputs)
    return model

def main(args):
    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # ImageDataGenerator for train/val/test
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        validation_split=0.20  # 80% train, 20% val
    )

    target_size = (224,224)
    batch_size = args.batch

    train_flow = train_gen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_flow = train_gen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    class_indices = train_flow.class_indices
    print("Found classes:", class_indices)
    with open(os.path.join(output_dir, 'classes.json'), 'w') as f:
        json.dump(class_indices, f)

    num_classes = len(class_indices)
    model = build_model(input_shape=(224,224,3), num_classes=num_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy', metrics=['accuracy'])

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(output_dir, 'best_model.h5'),
                                           save_best_only=True, monitor='val_accuracy'),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
    ]

    history = model.fit(
        train_flow,
        epochs=args.epochs,
        validation_data=val_flow,
        callbacks=callbacks
    )

    # Save final model too
    model.save(os.path.join(output_dir, 'final_model.h5'))
    print("Training finished. Models saved to:", output_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="Path to the folder that contains class subfolders.")
    p.add_argument("--output_dir", default="./model_out")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    main(args)
