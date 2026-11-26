"""Research Paper Analyzer package."""

import warnings

# PyMuPDF 1.24.x SWIG C-extension types omit __module__, triggering a Python 3.11+ DeprecationWarning.
warnings.filterwarnings(
    "ignore",
    message=r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no __module__ attribute",
    category=DeprecationWarning,
)
