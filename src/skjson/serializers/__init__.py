"""Serializer registry -- importing this package auto-registers all serializers."""

from __future__ import annotations

# Import all serializer modules to trigger their register_serializer() calls.
from . import linear       # noqa: F401
from . import tree         # noqa: F401
from . import naive_bayes  # noqa: F401
from . import svm          # noqa: F401
from . import neighbors    # noqa: F401
from . import preprocessing  # noqa: F401
