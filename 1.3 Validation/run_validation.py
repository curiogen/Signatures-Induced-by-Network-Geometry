# Run every validation check in the order of the study, with ONE shared random
# stream for the checks that use random numbers (see validation_common.py).
# Same outputs as running the individual scripts one by one.

import convergence
import empirical_distance
import mode_similarity
import model_distance
import redundancy
import stability
import subsample_overlap
from validation_common import save, validation_rng

if __name__ == "__main__":
    rng = validation_rng()
    save(convergence.compute(rng), "convergence.csv")
    print("convergence done", flush=True)
    s, b = stability.compute(rng)
    save(s, "stability.csv")
    save(b, "stability_baseline.csv")
    r, g = redundancy.compute()
    save(r, "redundancy.csv")
    save(g, "redundancy_groups.csv", float_format=None)
    save(model_distance.compute(rng), "model_distance.csv")
    save(empirical_distance.compute(rng), "empirical_distance.csv")
    save(mode_similarity.compute(), "mode_similarity.csv")
    save(subsample_overlap.compute(), "subsample_overlap.csv")
    print("validation done")
