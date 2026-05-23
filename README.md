# Bare Metal ML

Every algorithm here is implemented from raw NumPy and proven equivalent to scikit-learn by automated parity tests.

## Quickstart

```bash
python -m pip install -e ".[dev]"
pytest -q
```

```python
import numpy as np
from bareml import LogisticRegression
X = np.array([[-2.0, -1.0], [-1.0, -2.0], [1.0, 2.0], [2.0, 1.0]])
y = np.array([0, 0, 1, 1])
model = LogisticRegression().fit(X, y)
predictions = model.predict(X)
```

The executed [heart disease notebook](demo/heart_disease.ipynb) compares bareml and scikit-learn models on the UCI dataset using the same split, preprocessing, and bareml metrics.

