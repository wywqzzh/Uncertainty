"""Fixed screen geometry; no imports from the categorical project."""

import numpy as np

PATHS = np.array([[1, 3, 7], [1, 3, 8], [1, 4, 9], [1, 4, 10],
                  [2, 5, 11], [2, 5, 12], [2, 6, 13], [2, 6, 14]])
PRIOR_MEAN = 0.
PRIOR_VARIANCE = 7. / 15.


def geometry():
    a = 1. + np.sqrt(3.) / 2.
    coordinates = np.array([[0., 0.], [-1., 0.], [1., 0.],
        [-a, .5], [-a, -.5], [a, .5], [a, -.5], [-a, 1.5],
        [-a-1., .5], [-a-1., -.5], [-a, -1.5], [a, 1.5],
        [a+1., .5], [a+1., -.5], [a, -1.5]])
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=-1)
    return coordinates, distances
