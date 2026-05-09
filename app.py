# Step 1: Import
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Step 2: Load dataset
df = pd.read_csv("creditcard.csv")

print("Dataset Loaded ✅")
print(df.head())

# Remove unwanted column
if "Unnamed: 0" in df.columns:
    df = df.drop("Unnamed: 0", axis=1)

# Step 3: Drop unnecessary columns
df = df.drop([
    'trans_date_trans_time',
    'cc_num',
    'first',
    'last',
    'street',
    'city',
    'state',
    'zip',
    'dob',
    'trans_num'
], axis=1)

# Step 4: Encode categorical columns
label_encoders = {}

for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("Encoding Done ✅")

# ⚡ Reduce size for faster training (important)
df = df.sample(n=50000, random_state=42)

print("Data reduced for fast training ✅")

# Step 5: Features & target
print("Step 5 starting...")
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

# Step 6: Train-test split
print("Step 6 starting...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 7: Train model
print("Step 7 starting...")
model = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

print("Model Trained ✅")

# Step 8: Predict
y_pred = model.predict(X_test)

# Step 9: Evaluate
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000, class_weight='balanced')
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("\n🔹 Logistic Regression")
print(classification_report(y_test, y_pred_lr))


sample = X_test.iloc[0:1]
prediction = model.predict(sample)

if prediction[0] == 1:
    print("\n🚨 Fraud Transaction Detected")
else:
    print("\n✅ Legitimate Transaction")

    cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

