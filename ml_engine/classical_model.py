import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

def train_classical_model(data_file='synthetic_healthcare_data.csv', model_file='classical_model.keras'):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, data_file)
    model_path = os.path.join(script_dir, model_file)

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

    # Build a simple classical neural network
    print("Building and training the model...")
    model = Sequential([
        Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid') # Binary classification
    ])

    # Compile the model
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Train the model
    # Suppress verbose output for cleaner terminal execution
    history = model.fit(X_train_scaled, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=0)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy:.4f}")

    # Save the model
    model.save(model_path)
    print(f"Model successfully saved to {model_path}")

if __name__ == "__main__":
    train_classical_model()
