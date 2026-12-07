// test_zonotope_rand_point_torch - zonotope rand_point over a batch of sets: each member's points
//
// lie in its own set

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger, Adrian Kulmburg, Severin Prenitzer
// CORA: contSet/@zonotope/randPoint_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/zonotope/zonotope.h"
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

double max_diff(const torch::Tensor &a, const torch::Tensor &b) {
    return (a.to(torch::kCPU) - b.to(torch::kCPU)).abs().max().item<double>();
}

/// Each batch member's random points lie in that member's set: along random directions the
/// best point stays under the member's support.
void batched_rand_point(const torch::TensorOptions &opts, const std::string &where) {
    const int64_t S = 3, n = 3, m = 4, N = 500;
    cora::Rng rng(3);
    const torch::Tensor c = torch::randn({S, n}, opts) * 5.0, G = torch::randn({S, m, n}, opts);
    const Zonotope Z(from_torch(c), from_torch(G));
    for (const bool extreme : {false, true}) {
        const torch::Tensor P = to_torch(Z.rand_point(N, rng, extreme ? "extreme" : "standard"));
        check(P.sizes().vec() == std::vector<int64_t>({S, N, n}),
              where + ": batched rand_point shape");
        bool inside = true;
        for (int k = 0; k < 20; ++k) {
            const torch::Tensor d = torch::randn({n}, opts);
            const torch::Tensor rho = to_torch(Z.support_function(from_torch(d))).reshape({S});
            const torch::Tensor best = std::get<0>(P.matmul(d).reshape({S, N}).max(-1));
            inside &= (best - rho).max().item<double>() <= 1e-9;
        }
        check(inside, where + ": batched points stay in their own set");
    }

    // The same seed draws the same points, on any device.
    cora::Rng a(7), b(7);
    check(max_diff(to_torch(Z.rand_point(20, a)), to_torch(Z.rand_point(20, b))) == 0.0,
          where + ": seeded batched draws");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_device([](const torch::TensorOptions &opts, const std::string &where) {
        batched_rand_point(opts, where);
    });
    return test::finish("zonotope rand_point (libtorch)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
