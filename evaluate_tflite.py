# evaluate_tflite.py
# Usage:
#   python evaluate_tflite.py --tflite ./model_out/model_int8.tflite --test_dir "C:\...\Recyclable\Recyclable" --classes ./model_out/classes.json

import argparse, json, os
import numpy as np
import tensorflow as tf
import cv2
from sklearn.metrics import classification_report, confusion_matrix

def load_interpreter(tflite_path):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    return interpreter

def preprocess(img_path, input_type):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))
    img = img.astype('float32') / 255.0
    if input_type == np.uint8:
        return (img * 255).astype(np.uint8)
    return img

def predict(interpreter, img_arr):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_data = np.expand_dims(img_arr, axis=0)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]['index'])
    return np.argmax(out, axis=1)[0]

def evaluate(tflite_path, test_dir, classes_path):
    with open(classes_path,'r') as f:
        class_indices = json.load(f)
    # invert mapping to get names in order of index
    inv = {v:k for k,v in class_indices.items()}
    interpreter = load_interpreter(tflite_path)
    input_type = interpreter.get_input_details()[0]['dtype']

    y_true = []
    y_pred = []
    for class_name, idx in class_indices.items():
        folder = os.path.join(test_dir, class_name)
        if not os.path.isdir(folder):
            continue
        for fn in os.listdir(folder):
            if not fn.lower().endswith(('.jpg','.jpeg','.png')):
                continue
            p = os.path.join(folder, fn)
            img = preprocess(p, input_type)
            pred = predict(interpreter, img)
            y_true.append(idx)
            y_pred.append(pred)

    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=[inv[i] for i in range(len(inv))]))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tflite", required=True)
    p.add_argument("--test_dir", required=True)
    p.add_argument("--classes", required=True)
    args = p.parse_args()
    evaluate(args.tflite, args.test_dir, args.classes)
