# Hybrid-Quantum-Classical Neural Networks for Assistive Healthcare Analytics

This project is an end-to-end web application that leverages a state-of-the-art hybrid Quantum-Classical neural network to predict patient risk levels based on clinical metrics (Age, Blood Pressure, Cholesterol).

## Architecture 

The application architecture spans three main layers:
1. **Frontend (HTML/CSS/Vanilla JS)**: A responsive doctor/patient portal for health metric entry. Submits requests safely and displays dynamic Base64 risk charts outputted from Python via Node.js. 
2. **Backend (Node.js/Express)**: Acts as an API gateway mapping incoming asynchronous POST requests directly to a persistent local Python runtime using `child_process.spawn()`. It proxies predictions back cleanly.
3. **ML Engine (Python Stack)**: Runs the mathematical core of the tool. 
   - Uses **Pandas/NumPy** for data synthesis and preprocessing.
   - **TensorFlow & Keras** act as the underlying machine learning orchestrators.
   - **Qiskit** provides a simulated Parameterized Quantum Circuit (PQC), embedded within Keras as a custom TensorFlow layer (`TFKerasLayer`). The circuit encodes classical healthcare data onto quantum states with a `ZZFeatureMap` and learns entanglements using a `RealAmplitudes` ansatz, predicting final probability observables.
   - **Matplotlib** dynamically draws inference gauges/bar charts directly into memory boundaries (no temp files), passing Base64 representations securely to Express.

## Resolving CORS Issues (Context)
Because this application uses the `express.static()` middleware built right into the Node.js server itself (`http://localhost:3000/`), **there are no CORS (Cross-Origin Resource Sharing) restrictions**. The frontend origin and the `/api/predict` backend API origin fundamentally share the exact same protocol, domain, and port. Browsers implicitly trust these requests.

## How To Run Locally

### 1. Setup the Python Machine Learning Environment (Windows)
Navigate to the machine learning directory and build a secluded virtual environment.
```powershell
cd ml_engine
python -m venv venv
.\venv\Scripts\activate

# Install the necessary scientific libraries (including Qiskit ML)
pip install -r requirements.txt
pip install qiskit-machine-learning

# Generate the dataset CSV file
python generate_data.py

# Train the baseline classical model
python classical_model.py

# Train the Qiskit Hybrid Quantum Neural Network (Takes time!)
python hybrid_quantum_model.py
```
*Note: Make sure `hybrid_model_weights.weights.h5` successfully outputs inside the `ml_engine` folder.*

### 2. Setup the Node.js Express Server
Open a new terminal window specifically for the API service:
```powershell
cd backend
npm install
npm start
```
The console will say: `Server listening on port 3000`.

### 3. Access the Health Portal
In your web browser, navigate to:
```text
http://localhost:3000/
```
Fill out the test form, click "Run Quantum Assessment", and the Express server will safely orchestrate the quantum physics simulation engine silently against the trained weights!
