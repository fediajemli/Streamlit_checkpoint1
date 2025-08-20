import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset
df = pd.read_csv("data/Expresso_churn_dataset.csv")

# 2. Sample data (10%) for fast testing
df = df.sample(frac=0.1, random_state=42)

# 3. Fill missing values
df = df.fillna(0)

# 4. Encode categorical features
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype("category").cat.codes

# 5. Define X and y
target = "CHURN"  # change if needed
X = df.drop(columns=[target])
y = df[target]

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model (fewer trees for speed)
model = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 8. Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# 9. Save model in 'models' folder
os.makedirs("models", exist_ok=True)
joblib.dump((model, list(X.columns)), "models/model.pkl")
print("✅ Model saved to models/model.pkl")
