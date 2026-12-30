# Documentation index

This is the documentation for `pearson_py` release candidate 0.2.0rc1.

| Task | Document |
|---|---|
| Install and verify a source build | [Installation](INSTALLATION.md) |
| Understand moment conventions and construction | [User guide](USER_GUIDE.md) |
| Trace the equations, classification and supports | [Research methods and taxonomy](RESEARCH_METHODS.md) |
| Compare observed errors with their limits | [Version 0.2.0rc1, December 30 build](ACCURACY_0.2.0rc1_2026-12-30.md) |
| Reproduce the results using an installed package | [Installed build verification](NUMERICAL_VALIDATION.md#reproducing-an-installed-build) |
| Identify the software used in a study | [Citation guidance](../README.md#citing-the-software) and [metadata](../CITATION.cff) |
| Fit by likelihood or L-moments and inspect simulation results | [Estimator guide](ESTIMATION.md) |
| Look up exact parameter names and methods | [API reference](API_REFERENCE.md) |
| Run small independent comparisons | [Tutorials](TUTORIALS.md) |
| Find a short usage recipe | [Quick reference](QUICK_START_VISUAL.md) |
| Execute the plotting tutorial | [Notebook](examples/quickstart_guide.ipynb) |
| Understand the corrected API | [Migration notes](../MIGRATION.md) |
| Develop and test the project | [Contributing](../CONTRIBUTING.md) |
| Reproduce public numerical checks | [Numerical policy](NUMERICAL_VALIDATION.md) |

Construction accepts Pearson kurtosis (normal=3); public SciPy-style statistics
return excess kurtosis (normal=0). MM selects the family. MLE and
LMOM require a supported family and its identifying constraints. Consult the evidence and numerical
policy before relying on extreme parameter or probability regimes.
