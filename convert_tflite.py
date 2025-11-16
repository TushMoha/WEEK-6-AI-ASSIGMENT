# convert_tflite.py
# Usage:
#   python convert_tflite.py --h5 ./model_out/best_model.h5 --out_dir ./model_out --rep_dir "C:\path\to\rep_images"
# rep_dir should contain a small set of images (one per class or more) for quantization calibration.

import tensorflow as tf
import argparse, os

def convert_float(h5_path, out_path):
    model = tf.keras.models.load_model(h5_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_model)
    print("Saved float32 tflite:", out_path)

def convert_int8(h5_path, out_path, rep_data_dir):
    model = tf.keras.models.load_model(h5_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_data_gen():
        import cv2, numpy as np
        files = []
        for root,_,names in os.walk(rep_data_dir):
            for n in names:
                if n.lower().endswith(('.jpg','.jpeg','.png')):
                    files.append(os.path.join(root,n))
        files = files[:200]  # cap
        for f in files:
            img = cv2.imread(f)
            img = cv2.resize(img, (224,224))
            img = img.astype('float32') / 255.0
            img = np.expand_dims(img, axis=0)
            yield [img]

    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()
    with open(out_path, 'wb') as f:
        f.write(tflite_model)
    print("Saved INT8 tflite:", out_path)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--rep_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    convert_float(args.h5, os.path.join(args.out_dir, 'model_float32.tflite'))
    convert_int8(args.h5, os.path.join(args.out_dir, 'model_int8.tflite'), args.rep_dir)
