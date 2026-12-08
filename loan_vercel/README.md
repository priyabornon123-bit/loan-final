# Loan Approval Prediction (SVM)

## Run locally
    pip install -r requirements.txt
    python app.py

## Deploy on Vercel
1. Push these files to a new GitHub repository (app.py at the root).
2. On vercel.com choose Add New > Project, import it and click Deploy.

## About model.json
It holds the weights of svc_model.pkl, so Vercel does not need scikit-learn.
The scaler mean and std were recovered from the model's support vectors,
because the fitted preprocessor was not supplied.
