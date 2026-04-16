document.getElementById('health-form').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const age = document.getElementById('age').value;
    const bp = document.getElementById('bp').value;
    const chol = document.getElementById('chol').value;
    
    const spinner = document.getElementById('spinner');
    const resultContainer = document.getElementById('result-container');
    const riskText = document.getElementById('risk-text');
    const chartImage = document.getElementById('chart-image');
    
    // UI Reset
    spinner.style.display = 'block';
    resultContainer.style.display = 'none';
    
    try {
        // Implement a 60-second timeout using AbortController
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 60000);

        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                age: parseFloat(age),
                bp: parseFloat(bp),
                chol: parseFloat(chol)
            }),
            signal: controller.signal
        });
        
        clearTimeout(timeoutId);
        
        const data = await response.json();
        spinner.style.display = 'none';
        
        if (!response.ok) {
            throw new Error(data.error || 'Failed to fetch prediction');
        }
        
        // Populate results
        resultContainer.style.display = 'block';
        
        const probabilityPct = (data.prediction_probability * 100).toFixed(2);
        
        if (data.is_high_risk) {
            riskText.innerHTML = `Assessment: <span class="risk-high">High Risk</span> (${probabilityPct}%)`;
        } else {
            riskText.innerHTML = `Assessment: <span class="risk-low">Low Risk</span> (${probabilityPct}%)`;
        }
        
        chartImage.src = data.chart_base64;
        
    } catch (err) {
        spinner.style.display = 'none';
        
        if (err.name === 'AbortError') {
            alert('Error: The prediction request timed out. The quantum simulation took too long to process (default limit: 60s).');
        } else {
            alert('Error: ' + err.message);
        }
    }
});