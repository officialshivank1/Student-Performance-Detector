import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pickle
import json
import os

# Create model directory
if not os.path.exists('models'):
    os.makedirs('models')

# Load dataset
df = pd.read_csv('dataset/students.csv')

# Features and target
X = df[['Attendance', 'Internal_Marks', 'Assignment_Score', 'Study_Hours', 'Participation']]
y = df['Performance_Label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5)
}

performance = {}
best_model_name = ""
best_accuracy = 0

# Train and Evaluate
for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    
    performance[name] = {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2)
    }
    
    # Save individual models
    with open(f'models/{name.lower().replace(" ", "_")}.pkl', 'wb') as f:
        pickle.dump(clf, f)
        
    if acc > best_accuracy:
        best_accuracy = acc
        best_model_name = name

# Save performance metadata
with open('models/model_metadata.json', 'w') as f:
    json.dump({
        "best_model": best_model_name,
        "all_performance": performance
    }, f, indent=4)

# Save the absolute best model as the main model for app.py
best_model = models[best_model_name]
with open('models/model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

print(f"Model Training Complete!")
print(f"Winner: {best_model_name} with {performance[best_model_name]['accuracy']}% accuracy.")
print("Full Performance Report:")
print(json.dumps(performance, indent=4))
