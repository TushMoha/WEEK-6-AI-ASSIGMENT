# run_inference_demo.py
# Usage:
#   python run_inference_demo.py --tflite ./model_out/model_int8.tflite --classes ./model_out/classes.json --image C:\path\to\example.jpg

import argparse, json, numpy as np, cv2, tensorflow as tf, os

def load_labels(js):
    with open(js,'r') as f:
        d = json.load(f)
    # invert
    inv = {v:k for k,v in d.items()}
    return inv

def preprocess(img_path, input_type):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))
    img = img.astype('float32') / 255.0
    if input_type == np.uint8:
        img = (img * 255).astype(np.uint8)
    return img

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tflite", required=True)
    p.add_argument("--classes", required=True)
    p.add_argument("--image", required=True)
    args = p.parse_args()

    labels = load_labels(args.classes)
    interpreter = tf.lite.Interpreter(model_path=args.tflite)
    interpreter.allocate_tensors()
    input_type = interpreter.get_input_details()[0]['dtype']

    img = preprocess(args.image, input_type)
    input_data = np.expand_dims(img, axis=0)
    interpreter.set_tensor(interpreter.get_input_details()[0]['index'], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(interpreter.get_output_details()[0]['index'])
    prob = tf.nn.softmax(output[0])
    pred_idx = int(np.argmax(prob))
    pred_name = labels[pred_idx]
    print(f"Predicted: {pred_name}  (index {pred_idx})")
    print("Raw output:", output)
    print("Probabilities:", prob.numpy())
