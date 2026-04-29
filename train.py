import pandas as pd
import numpy as np
import torch
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report
)
from imblearn.over_sampling import SMOTE
from pytorch_tabnet.tab_model import TabNetClassifier

# =====================================
# Create model directory
# =====================================
os.makedirs("model", exist_ok=True)

# =====================================
# Load Dataset
# =====================================
df = pd.read_csv("dataset/healthcare-dataset-stroke-data.csv")
df = df.drop(columns=["id"])

# =====================================
# Handle Missing Values
# =====================================
df["bmi"] = df["bmi"].fillna(df["bmi"].mean())
df["smoking_status"] = df["smoking_status"].fillna("Unknown")

print("\nMissing values check:\n", df.isnull().sum())

# =====================================
# Encode categorical features
# =====================================
categorical_cols = [
    "gender", "ever_married",
    "work_type", "Residence_type",
    "smoking_status"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

joblib.dump(encoders, "model/encoders.pkl")

# =====================================
# Split Features and Target
# =====================================
X = df.drop("stroke", axis=1)
y = df["stroke"]

# Ensure no NaN before SMOTE
X = X.fillna(0)

# =====================================
# Apply SMOTE
# =====================================
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# =====================================
# Train/Test Split
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled,
    test_size=0.2,
    random_state=42
)

X_train = X_train.values
X_test = X_test.values
y_train = y_train.values
y_test = y_test.values

# =====================================
# TabNet Model
# =====================================
model = TabNetClassifier(
    n_d=16,
    n_a=16,
    n_steps=5,
    gamma=1.5,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    mask_type="entmax"
)

# =====================================
# Train Model
# =====================================
model.fit(
    X_train,
    y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    eval_name=['train', 'valid'],
    eval_metric=['accuracy'],
    max_epochs=40,
    patience=20,
    batch_size=1024
)

# =====================================
# Save Model
# =====================================
model.save_model("model/tabnet_stroke")

# =====================================
# FIXED Epoch History Saving
# =====================================
if hasattr(model, "history") and hasattr(model.history, "history"):

    history_dict = model.history.history

    epoch_df = pd.DataFrame(history_dict)

    epoch_df["epoch"] = range(1, len(epoch_df) + 1)

    epoch_df.to_csv("model/epoch_training_details.csv", index=False)

    print("✅ Epoch details saved successfully.")

else:
    print("⚠ No epoch history found.")

# =====================================
# Evaluation
# =====================================
preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, preds)
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = auc(fpr, tpr)
cm = confusion_matrix(y_test, preds)

print("\nFinal Accuracy:", round(accuracy, 4))
print("ROC AUC:", round(roc_auc, 4))

# =====================================
# Save Metrics CSV
# =====================================
metrics_dict = {
    "Accuracy": [accuracy],
    "ROC_AUC": [roc_auc],
    "True_Negative": [cm[0][0]],
    "False_Positive": [cm[0][1]],
    "False_Negative": [cm[1][0]],
    "True_Positive": [cm[1][1]]
}

pd.DataFrame(metrics_dict).to_csv("model/final_metrics.csv", index=False)
print("✅ Final metrics saved.")

# =====================================
# Save Classification Report
# =====================================
report = classification_report(y_test, preds, output_dict=True)
pd.DataFrame(report).transpose().to_csv("model/classification_report.csv")
print("✅ Classification report saved.")

# =====================================
# Save ROC Curve Image
# =====================================
plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - TabNet")
plt.savefig("model/roc_curve.png")
plt.close()
print("✅ ROC curve image saved.")

# =====================================
# Save Confusion Matrix Image
# =====================================
plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.savefig("model/confusion_matrix.png")
plt.close()
print("✅ Confusion matrix image saved.")

print("\n🎉 Training Complete Successfully!")
