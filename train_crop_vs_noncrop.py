import os
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

DATASET_PATH = "data"

X = []
y = []

def extract_features(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    r = img[:, :, 0].mean()
    g = img[:, :, 1].mean()
    b = img[:, :, 2].mean()

    green_ratio = g / (r + b + 1e-6)

    return [r, g, b, green_ratio]

# Crop images → label 1
for file in os.listdir(os.path.join(DATASET_PATH, "crop_images")):
    path = os.path.join(DATASET_PATH, "crop_images", file)
    X.append(extract_features(path))
    y.append(1)

# Non-crop images → label 0
for file in os.listdir(os.path.join(DATASET_PATH, "non_crop")):
    path = os.path.join(DATASET_PATH, "non_crop", file)
    X.append(extract_features(path))
    y.append(0)

X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))

joblib.dump(model, "vegetation_model.pkl")
print("✅ Model saved as vegetation_model.pkl")
