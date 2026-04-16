import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN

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

def create_qnn():
    """
    Creates a Parameterized Quantum Circuit (PQC) and wraps it in an EstimatorQNN.
    """
    # 1. Feature Map: Encodes classical data into quantum states.
    # ZZFeatureMap is a popular choice for data classification to encode data into qubits.
    # We use 2 qubits, meaning our classical layer before this must output a 2-dimensional vector.
    feature_map = ZZFeatureMap(feature_dimension=2, reps=1)

    # 2. Ansatz (Variational Form): Contains the trainable parameters of our quantum layer.
    # RealAmplitudes consists of Ry rotations and CX entangling gates. 
    # It learns representations that map to our target classes.
    ansatz = RealAmplitudes(num_qubits=2, reps=1)

    # 3. Combine them into a single quantum circuit
    qc = QuantumCircuit(2)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    # 4. Define an observable for measurement. 
    # We measure the Pauli Z operator on both qubits (ZZ).
    observable = SparsePauliOp.from_list([("ZZ", 1)])

    # 5. Create EstimatorQNN
    estimator = StatevectorEstimator()
    qnn = EstimatorQNN(
        circuit=qc,
        estimator=estimator,
        observables=observable,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters
    )
    return qnn

def train_hybrid_model(data_file='synthetic_healthcare_data.csv'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, data_file)

    if not os.path.exists(data_path):
        print(f"Error: {data_file} not found. Please run generate_data.py first.")
        return

    # Load data
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)

    # Separate features and target
    X = df[['Age', 'Blood_Pressure', 'Cholesterol']].values
    y = df['Risk_Level'].values

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Preprocessing - scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("Building Quantum Neural Network (QNN)...")
    qnn = create_qnn()
    
    # Wrap QNN into Keras Layer so it integrates seamlessly with tf.keras.Sequential
    quantum_layer = QNNLayer(qnn, name="quantum_layer")

    print("Building Hybrid Model...")
    model = Sequential([
        Input(shape=(3,)),
        
        # Classical feature extraction layer:
        # Compresses our 3 features down to 2, mapping it to the 2-qubits of the quantum model.
        Dense(2, activation='relu', name="classical_dense_encoder"),
        
        # The Quantum Layer:
        quantum_layer,
        
        # Final classical readout layer:
        # Maps the expectation value output by the Estimator to a final probability [0, 1].
        Dense(1, activation='sigmoid', name="classical_dense_decoder")
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    print("Training Hybrid Model (quantum simulations are slow, this may take a while)...")
    # Reduced epochs for demonstration since exact quantum state simulation is computationally heavy.
    model.fit(X_train_scaled, y_train, epochs=3, batch_size=16, validation_split=0.2)
    
    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy:.4f}")

    # Note: Keras has difficulty saving full models with custom TFKerasLayer components out-of-the-box.
    # Saving the weights is a more reliable way to persist the hybrid model.
    weights_path = os.path.join(script_dir, 'hybrid_model_weights.weights.h5')
    model.save_weights(weights_path)
    print(f"Model weights successfully saved to {weights_path}")

if __name__ == "__main__":
    train_hybrid_model()
