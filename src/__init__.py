"""ECG-FM wearable-robustness study package."""
# Note: `analysis` is intentionally NOT eagerly imported here -- it forces the
# matplotlib "Agg" backend, which we only want in the headless script. Import it
# explicitly (`from src import analysis`) when you need the figure builders.
from . import (config, utils, data, corruptions, encoders, probes, metrics,
               data_chapman, embedding_cache, bootstrap, pipeline)

__all__ = ["config", "utils", "data", "corruptions", "encoders", "probes",
           "metrics", "data_chapman", "embedding_cache", "bootstrap", "pipeline"]
