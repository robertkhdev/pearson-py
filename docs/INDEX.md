# Documentation index

This is the documentation for the `pearson_py` research beta.

| Task | Document |
|---|---|
| Install and verify a source build | [Installation](INSTALLATION.md) |
| Understand moment conventions and construction | [User guide](USER_GUIDE.md) |
| Look up exact parameter names and methods | [API reference](API_REFERENCE.md) |
| Run small independent comparisons | [Tutorials](TUTORIALS.md) |
| Find a short usage recipe | [Quick reference](QUICK_START_VISUAL.md) |
| Execute the plotting tutorial | [Notebook](examples/quickstart_guide.ipynb) |
| Understand the corrected API | [Migration notes](../MIGRATION.md) |
| Develop and test the project | [Contributing](../CONTRIBUTING.md) |
| Reproduce public numerical checks | [Numerical policy](NUMERICAL_VALIDATION.md) |

Construction accepts Pearson kurtosis (normal=3); public SciPy-style statistics
return excess kurtosis (normal=0). MM fitting is implemented. MLE is unavailable,
and LMOM currently uses the MM fallback. Consult the evidence and numerical
policy before relying on extreme parameter or probability regimes.
