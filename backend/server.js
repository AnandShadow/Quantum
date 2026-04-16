const express = require('express');
const { spawn } = require('child_process');
const path = require('path');

const app = express();
const port = process.env.PORT || 3000;

app.use(express.json());

// Serve frontend static files
app.use(express.static(path.join(__dirname, '../frontend')));

app.post('/api/predict', (req, res) => {
    const { age, bp, chol } = req.body;

    if (age === undefined || bp === undefined || chol === undefined) {
        return res.status(400).json({ error: "Missing required patient data: age, bp, and/or chol" });
    }

    // Reference the python executable from the isolated ml_engine virtual environment
    const pythonExe = path.join(__dirname, '../ml_engine/venv/Scripts/python.exe');
    const predictScript = path.join(__dirname, '../ml_engine/predict.py');

    // Spawn the child process
    const pythonProcess = spawn(pythonExe, [
        predictScript,
        '--age', age,
        '--bp', bp,
        '--chol', chol
    ]);

    let outputString = '';
    let errorString = '';

    pythonProcess.stdout.on('data', (data) => {
        outputString += data.toString();
    });

    pythonProcess.stderr.on('data', (data) => {
        errorString += data.toString();
    });

    pythonProcess.on('close', (code) => {
        if (code !== 0) {
            console.error(`Python script exited with code ${code}: ${errorString}`);
            return res.status(500).json({ 
                error: "Prediction generation failed", 
                details: errorString 
            });
        }

        try {
            const result = JSON.parse(outputString);
            
            // Check if python passed an internal logic error properly formatted
            if (result.error) {
                return res.status(500).json({ error: result.error });
            }
            
            return res.status(200).json(result);
            
        } catch (parseError) {
            console.error("Failed to parse JSON from Python script. Raw output:", outputString);
            return res.status(500).json({ 
                error: "Prediction script returned invalid data format",
                rawOutput: outputString
            });
        }
    });
});

app.listen(port, () => {
    console.log(`Server listening on port ${port}`);
});
