# skjson

Export scikit-learn models to JSON for cross-language inference.

## Installation

```bash
pip install skjson
```

## Quick Start

```python
import skjson
from sklearn.linear_model import LinearRegression
import numpy as np

# Train
model = LinearRegression().fit(np.array([[1], [2], [3]]), np.array([1, 2, 3]))

# Export
skjson.save(model, "model.json", feature_names=["x"])

# Load & predict (no sklearn needed)
predictor = skjson.load("model.json")
predictions = predictor.predict([[4], [5]])
```

## Demo

Check out the [demo notebook](demo.ipynb) for an example training a Random Forest on the Iris dataset:

```python
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import skjson

# Load the Iris dataset and split
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest classifier
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

# Export the trained model to JSON
skjson.save(clf, 'demo.json')

# Load and reuse the model
predictor = skjson.load("demo.json")
```

## Future Directions

- Support for scikit-learn `Pipeline` objects and feature unions.
- npm package for inference using our json models
- Support for sklearn.neural_network models

## Note
- This project built with Google Gemini and Claude Opus.
- If you wish to contribute, please contact me. 