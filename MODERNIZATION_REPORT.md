# Synthetic data notebook modernization

- All eight teaching notebooks retained and historical outputs cleared.
- Update scalar extraction for tslearn predictions to NumPy 2-compatible item().
- Replace legacy pydbgen/Faker incompatibility with direct Faker providers (fictional data).
- Preserve Gaussian mixture invalid-input demonstrations as explicit expected failures; correct mixture index sampling and migrate seaborn plotting.
- Use canonical local utility import paths and CPU regression CI.
- CI uses a smaller documented drift-classifier sample budget, not a claim of full training performance.
