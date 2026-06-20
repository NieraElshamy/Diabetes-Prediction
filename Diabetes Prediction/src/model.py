import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

os.makedirs("workspace", exist_ok=True)
os.makedirs("src", exist_ok=True)
os.makedirs("dataset", exist_ok=True)

dataset_path = "dataset/diabetes.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError("Dataset not found! Ensure 'diabetes.csv' exists in the 'dataset/' folder.")

data = pd.read_csv(dataset_path)


def perform_eda(data):
    print("Dataset Head:\n", data.head())
    print("\nDataset Info:")
    print(data.info())
    print("\nDataset Description:\n", data.describe())
    print("\nNull Values:\n", data.isnull().sum())

perform_eda(data)

features = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'Body Mass Index', 'DiabetesPedigreeFunction', 'Age'
]

def preprocess_data(data):
    X = data[features]
    y = data['Outcome']  
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y

X, y = preprocess_data(data)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


model = RandomForestClassifier(random_state=42, n_estimators=100)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:", classification_report(y_test, y_pred))
