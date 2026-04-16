import numpy as np
import pandas as pd
import os

def generate_synthetic_data(num_samples=1000, output_file='synthetic_healthcare_data.csv'):
    np.random.seed(42)
    
    # Generate synthetic features
    age = np.random.randint(18, 90, size=num_samples)
    blood_pressure = np.random.normal(120, 15, size=num_samples).astype(int)
    cholesterol = np.random.normal(200, 40, size=num_samples).astype(int)
    
    # Generate a target variable 'Risk_Level' (0 or 1) based on some heuristics
    # Higher age, blood pressure, and cholesterol increase the chance of being high risk (1)
    risk_prob = (age / 100.0) * 0.3 + (blood_pressure / 200.0) * 0.3 + (cholesterol / 300.0) * 0.4
    # Normalize somewhat and add noise
    risk_prob = risk_prob + np.random.normal(0, 0.1, size=num_samples)
    
    risk_level = (risk_prob > 0.6).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Blood_Pressure': blood_pressure,
        'Cholesterol': cholesterol,
        'Risk_Level': risk_level
    })
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Successfully generated {num_samples} records and saved to {output_file}")

if __name__ == "__main__":
    # Save in the same directory as the script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, 'synthetic_healthcare_data.csv')
    generate_synthetic_data(output_file=output_path)
