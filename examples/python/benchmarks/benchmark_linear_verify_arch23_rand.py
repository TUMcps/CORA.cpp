"""benchmark_linear_verify_arch23_rand - random benchmark of ARCH 2023

The instances of MATLAB CORA's benchmark_linear_verify_ARCH23_rand_<instance>.m, read from
benchmarks/data and verified with LinearSys.verify.

Syntax:
          python benchmarks/python/benchmark_linear_verify_ARCH23_rand.py [instance ...]

Outputs:
          one line 'benchmark,instance,result,time' per instance, as the MATLAB scripts

See also: the C++ program of the same name (benchmarks/cpp)
"""

# Authors:       Claude Sonnet 5.5
# Written:       02-November-2026
# Last update:   ---
# Reviewed:      ---

# -----------------------------------------  BEGIN CODE  ----------------------------------------- #

import benchmark_data


# Parameters --------------------------------------------------------------------------------

family = ["RAND01", "RAND02"]


# Verification ------------------------------------------------------------------------------

# system, R0, U, specifications and verifyAlg come from the data of each instance
benchmark_data.main(family)

# ----------------------------------------  END OF CODE  ----------------------------------------- #
