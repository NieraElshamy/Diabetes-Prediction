
# Diabetes Prediction Streamlit App

## Project Overview
This project demonstrates a complete machine learning workflow for Diabetes prediction using Streamlit for deployment.

## Project Structure
```
Project/
├── workspace/
│   └── notebook.ipynb
├── src/
│   ├── app.py                  # Streamlit web application
│   ├── model.py                # Model training script
│   └── trained_model.pkl       # Saved pre-trained model
├── dataset/
│   └── housing_data.csv        # Dataset for training
├── README.md                   # Project documentation
└── requirements.txt            # Project dependencies
```

## Setup and Installation
1. Clone the repository
2. Create a virtual environment
3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application
```bash
streamlit run src/app.py
```

## Model Details
- Algorithm: Random Forest Regression,LogisticRegression, DecisionTreeClassifier
- Features: Pregnancies, Glucose, BloodPressure,etc.

## Deployment Best Practices
- Model versioning
- Preprocessing artifact saving
- Interactive web interface
- Feature importance visualization
