import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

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

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
    )
    model.fit(X_train, y_train)

    # --- Agent modifies above this line ---

    elapsed = time.time() - start
    if elapsed > TIME_BUDGET_SECONDS:
        print(f"WARNING: training took {elapsed:.1f}s, over budget.")

    return model, X_val, y_val
