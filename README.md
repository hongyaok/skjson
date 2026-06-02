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

## Future Directions

- Support for scikit-learn `Pipeline` objects and feature unions.
- Expanded support for more model types and preprocessors.
- Inference engines in other languages (e.g., JavaScript, Rust, C++).

## Note
- This project utilised Google Antigravity and Github Copilot. 