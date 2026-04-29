import json
import time
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

TIME_BUDGET_SECONDS = 60


def train():
    with open("data.json") as f:
        data = json.load(f)

    X_train = np.array(data["X_train"])
    y_train = np.array(data["y_train"])
    X_val = np.array(data["X_val"])
    y_val = np.array(data["y_val"])

    start = time.time()

    # --- Agent modifies below this line ---

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", C=10, gamma="scale", random_state=42)),
    ])
    model.fit(X_train, y_train)

    # --- Agent modifies above this line ---

    elapsed = time.time() - start
    if elapsed > TIME_BUDGET_SECONDS:
        print(f"WARNING: training took {elapsed:.1f}s, over budget.")

    return model, X_val, y_val
