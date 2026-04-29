document.addEventListener("DOMContentLoaded", function () {

    const form = document.getElementById("form");
    const resultBox = document.getElementById("result");

    form.addEventListener("submit", function (e) {
        e.preventDefault();

        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());

        fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data)
        })
        .then(response => response.json())
        .then(data => {

            resultBox.style.display = "block";

            let probability = Number(data.Probability).toFixed(4);

            let message = "";
            let cssClass = "";

            if (data.Risk_Level === "VERY HIGH") {
                cssClass = "result-box high-risk";
                message = `
                    🚨 VERY HIGH RISK OF STROKE <br>
                    Probability: ${probability} <br>
                    Immediate emergency consultation required.
                `;
            }
            else if (data.Risk_Level === "HIGH") {
                cssClass = "result-box high-risk";
                message = `
                    ⚠ HIGH RISK OF STROKE <br>
                    Probability: ${probability} <br>
                    Please consult a doctor.
                `;
            }
            else if (data.Risk_Level === "MODERATE") {
                cssClass = "result-box moderate-risk";
                message = `
                    ⚠ MODERATE RISK <br>
                    Probability: ${probability} <br>
                    Lifestyle changes recommended.
                `;
            }
            else {
                cssClass = "result-box low-risk";
                message = `
                    ✅ LOW RISK OF STROKE <br>
                    Probability: ${probability}
                `;
            }

            resultBox.className = cssClass;
            resultBox.innerHTML = message;

        })
        .catch(error => {
            resultBox.style.display = "block";
            resultBox.className = "result-box high-risk";
            resultBox.innerHTML = "Error occurred. Please try again.";
        });

    });

});
