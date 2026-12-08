import json
import math
from pathlib import Path
from flask import Flask, render_template, request

app = Flask(__name__)
M = json.loads((Path(__file__).parent / "model.json").read_text())

CHOICES = {
    "Gender": ["Male", "Female"],
    "Married": ["No", "Yes"],
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["No", "Yes"],
    "Property_Area": ["Urban", "Semiurban", "Rural"],
    "Credit_History": ["1", "0"],
}
NUMBERS = {
    "ApplicantIncome": "Applicant income (monthly)",
    "CoapplicantIncome": "Co-applicant income (monthly)",
    "LoanAmount": "Loan amount (in thousands)",
    "Loan_Amount_Term": "Loan term (months)",
}


def features(v):
    """Same column order as the training ColumnTransformer."""
    flag = lambda name, value: float(v[name] == value)
    scaled = [(float(v[c]) - M["scale"][c][0]) / M["scale"][c][1]
              for c in ("ApplicantIncome", "CoapplicantIncome", "LoanAmount")]
    return [
        flag("Self_Employed", "No"), flag("Self_Employed", "Yes"),
        flag("Property_Area", "Rural"), flag("Property_Area", "Semiurban"),
        flag("Property_Area", "Urban"),
        flag("Gender", "Female"), flag("Gender", "Male"),
        flag("Married", "Yes"),
        *scaled,
        float(v["Loan_Amount_Term"]) / 12,
        float(v["Credit_History"]),
        float(CHOICES["Dependents"].index(v["Dependents"])),
        float(v["Education"] == "Graduate"),
    ]


def decision(x):
    """RBF-kernel SVM decision value; above 0 means approved."""
    return M["intercept"] + sum(
        a * math.exp(-M["gamma"] * sum((p - q) ** 2 for p, q in zip(s, x)))
        for s, a in zip(M["sv"], M["dual"]))


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            v = request.form.to_dict()
            if any(v[k] not in opts for k, opts in CHOICES.items()):
                raise ValueError
            if not all(0 <= float(v[k]) <= 1_000_000 for k in NUMBERS):
                raise ValueError
            result = "Loan Approved" if decision(features(v)) > 0 else "Loan Not Approved"
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template("index.html", choices=CHOICES, numbers=NUMBERS,
                           form=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run()
