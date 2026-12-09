// test_interval_rand_point_torch - interval rand_point over a batch of intervals

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@interval/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/interval/interval.h"
#include "cora/global/backend/torch.h"
#include "cora/global/rng.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void batched_interval_rand_point(const torch::TensorOptions &opts, const std::string &where) {
    const int64_t S = 4, n = 2, N = 300;
    cora::Rng rng(5);
    const torch::Tensor lo = torch::randn({S, n, 1}, opts),
                        hi = lo + torch::rand({S, n, 1}, opts) + 0.1;
    const Interval I(from_torch(lo.squeeze(-1)), from_torch(hi.squeeze(-1)));
    const torch::Tensor P = to_torch(I.rand_point(N, rng)).transpose(-1, -2); // columns (S, n, N)
    check(P.sizes().vec() == std::vector<int64_t>({S, n, N}), where + ": batched interval points");
    check((P - lo).min().item<double>() >= 0.0 && (hi - P).min().item<double>() >= 0.0,
          where + ": batched interval points stay in their interval");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_device([](const torch::TensorOptions &opts, const std::string &where) {
        batched_interval_rand_point(opts, where);
    });
    return test::finish("interval rand_point (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
