"""example_zoo_01 - a function bounded by several enclosures at once

The function sin(x) (x + 1) over [-1, 1]: interval arithmetic, Taylor models and affine arithmetic
give different ranges, and the zoo of all three intersects them.

Syntax:
          PYTHONPATH=build python examples/python/example_zoo_01.py

Outputs:
          the range by each method and by the zoo

See also: example_usage_01_intervals
"""

# Authors:       Claude Opus 5.6
# Written:       27-December-2026
# Last update:   ---
# Reviewed:      ---

# CORA authors: Matthias Althoff
# CORA: examples/contSet/example_zoo.m

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import numpy as np

from cora.sets import Interval, Zoo


# Parameters --------------------------------------------------------------------------------

box = Interval(np.array([-1.0]), np.array([1.0]))
methods = ["interval", "taylm(int)", "affine(int)"]
max_order = 3


# Function ----------------------------------------------------------------------------------

def f(x):
    """sin(x) (x + 1)"""
    return x.sin() * (x + 1.0)


# Range Bounding ----------------------------------------------------------------------------

# the range by each method alone
for method in methods:
    x = Zoo.from_interval(box, [method], max_order)[0]
    print(method, f(x).interval())

# the range by all of them at once
x = Zoo.from_interval(box, methods, max_order)[0]
print("zoo", f(x).interval())

# example completed

# ----------------------------------------  END OF CODE  ----------------------------------------- #
