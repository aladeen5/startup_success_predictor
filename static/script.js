const API_URL = "http://127.0.0.1:8000/predict";

// Adjust inputs to match your dataset features
const FEATURES = [
    // Add your dataset’s features EXACTLY as they appear in feature_order.json
    "category",
    "country",
    "funding_rounds",
    "funding_total_usd",
    "milestones",
    "age_first_funding_year",
    "relationship_status",
    "has_patents"
];

function generateInputs() {
    const div = document.getElementById("dynamic-inputs");
    FEATURES.forEach(f => {
        div.innerHTML += `
            <label>${f.replace(/_/g, " ").toUpperCase()}</label>
            <input type="text" id="${f}" />
        `;
    });
}

generateInputs();

document.getElementById("predict-form").addEventListener("submit", async function (e) {
    e.preventDefault();

    let payload = {};
    FEATURES.forEach(f => payload[f] = document.getElementById(f).value);

    let res = await fetch(API_URL, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
    });

    let data = await res.json();
    let resultDiv = document.getElementById("result");
    resultDiv.classList.remove("hidden");

    resultDiv.innerHTML = `
        <h3>Prediction Result</h3>
        <p><strong>Success Probability:</strong> ${(data.success_probability * 100).toFixed(2)}%</p>
        <p><strong>Startup Status:</strong> ${data.prediction === 1 ? "Likely to Succeed" : "High Risk of Failure"}</p>
    `;
});
