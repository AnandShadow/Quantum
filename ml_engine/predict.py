import os
import sys
import io
import argparse
import json
import base64

# Redirect stdout temporarily to suppress any noisy warnings from TF or Qiskit
# This ensures our final output to the Keras/Node.js server is strict JSON.
old_stdout = sys.stdout
sys.stdout = io.StringIO()

import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # FATAL

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.preprocessing import StandardScaler

class QNNLayer(tf.keras.layers.Layer):
    def __init__(self, qnn, **kwargs):
        super().__init__(**kwargs)
        self.qnn = qnn

    def build(self, input_shape):
        self.w = self.add_weight(
            name="qnn_weights",
            shape=(self.qnn.num_weights,),
            initializer=tf.keras.initializers.RandomUniform(minval=0.0, maxval=2.0 * np.pi),
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        @tf.custom_gradient
        def _qnn_eval(inputs_tf, weights_tf):
            def _forward(in_np, w_np):
                if len(in_np.shape) == 1:
                    in_np = in_np.reshape(1, -1)
                return self.qnn.forward(in_np, w_np).astype(np.float32)

            def _backward(in_np, w_np):
                if len(in_np.shape) == 1:
                    in_np = in_np.reshape(1, -1)
                _, grad_w = self.qnn.backward(in_np, w_np)
                return np.zeros_like(in_np, dtype=np.float32), grad_w.astype(np.float32)

            def grad_fn(dy):
                grad_x, grad_w = tf.numpy_function(_backward, [inputs_tf, weights_tf], [tf.float32, tf.float32])
                dy_reshaped = tf.reshape(dy, [-1, 1, 1])
                grad_w_reduced = tf.reduce_sum(dy_reshaped * grad_w, axis=0)
                return grad_x, grad_w_reduced[0]

            res = tf.numpy_function(_forward, [inputs_tf, weights_tf], tf.float32)
            res.set_shape([None, 1])
            return res, grad_fn
            
        return _qnn_eval(inputs, self.w)

# Import the quantum circuit generator from our previously built module
from hybrid_quantum_model import create_qnn

def main():
    parser = argparse.ArgumentParser(description="Predict patient risk using Hybrid Quantum Model")
    parser.add_argument('--age', type=float, required=True, help='Patient Age')
    parser.add_argument('--bp', type=float, required=True, help='Blood Pressure')
    parser.add_argument('--chol', type=float, required=True, help='Cholesterol')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'synthetic_healthcare_data.csv')
    weights_path = os.path.join(script_dir, 'hybrid_model_weights.weights.h5')

    if not os.path.exists(weights_path):
        raise FileNotFoundError("Model weights not found. Train the hybrid model first.")

    # 1. Re-fit scaled features to match training processing
    # (In a production environment, you would save the scaler using pickle or joblib during training)
    df = pd.read_csv(data_path)
    X_train = df[['Age', 'Blood_Pressure', 'Cholesterol']].values
    scaler = StandardScaler()
    scaler.fit(X_train)

    # Scale the patient inputs
    input_data = np.array([[args.age, args.bp, args.chol]])
    input_scaled = scaler.transform(input_data)

    # 2. Rebuild the hybrid Keras model precisely as it was built in training
    qnn = create_qnn()
    quantum_layer = QNNLayer(qnn, name="quantum_layer")

    model = Sequential([
        Input(shape=(3,)),
        Dense(2, activation='relu', name="classical_dense_encoder"),
        quantum_layer,
        Dense(1, activation='sigmoid', name="classical_dense_decoder")
    ])

    # Load the trained weights
    model.load_weights(weights_path)

    # 3. Predict the probability of high risk
    pred_prob = float(model.predict(input_scaled, verbose=0)[0][0])
    is_high_risk = bool(pred_prob > 0.5)

    # 4. Generate a horizontal Bar Chart (acts as a probability gauge)
    plt.figure(figsize=(6, 2))
    bars = plt.barh(['Risk Level'], [pred_prob], color='salmon' if is_high_risk else 'lightgreen')
    plt.xlim(0, 1)
    
    # Add a threshold line
    plt.axvline(x=0.5, color='black', linestyle='--', linewidth=1.5, label='Risk Threshold')
    plt.title('Hybrid Quantum Assessment Probability', fontsize=12)
    plt.xlabel('Probability')
    plt.gca().margins(y=0.2)
    plt.tight_layout()

    # Save to memory boundary as Base64 to transmit cleanly to Node
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode('utf-8')
    plt.close()

    # Formulate output structure
    output_data = {
        "age": args.age,
        "blood_pressure": args.bp,
        "cholesterol": args.chol,
        "prediction_probability": round(pred_prob, 4),
        "is_high_risk": is_high_risk,
        "chart_base64": f"data:image/png;base64,{img_base64}"
    }

    # 5. Restore stdout and print strict JSON
    sys.stdout = old_stdout
    print(json.dumps(output_data))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.stdout = old_stdout
        # Output any failures also as parsable JSON for the Node backend mapping
        print(json.dumps({"error": str(e)}))
