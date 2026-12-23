// test_cont_set_vertex_tensor - the vertices of a batch as one tensor

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// PROPERTY: coracpp/contSet/vertex_tensor
// PROPERTY: coracpp/contSet/vertex_tensor

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "sets/cont_set/private/priv_vertex_tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Random batches of three members: member k holds its vertices, then its last one again; a member
/// without a vertex is NaN.
void members_are_padded_by_their_last_vertex() {
    Rng rng(43);
    bool same = true;
    for (int trial = 0; trial < 30; ++trial) {
        std::vector<std::vector<double>> members;
        std::size_t most = 0;
        for (int k = 0; k < 3; ++k) {
            const auto p = std::size_t(rng.uniform(0.0, 3.999));
            members.push_back(rng.uniform(2 * p, -1.0, 1.0));
            most = p > most ? p : most;
        }
        const Tensor V = sets::priv_vertex_tensor(members, Tensor::zeros({3, 2}));
        same = same && V.shape() == Shape{3, int64_t(most), 2};
        const std::vector<double> data = V.data();
        // row i of member k
        for (std::size_t k = 0; same && k < 3; ++k) {
            const std::size_t p = members[k].size() / 2;
            for (std::size_t e = 0; e < 2 * most; ++e) {
                const double got = data[k * 2 * most + e];
                same = same && (p == 0 ? std::isnan(got)
                                       : got == members[k][e < 2 * p ? e : 2 * (p - 1) + e % 2]);
            }
        }
    }
    check(same, "the members, padded");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    members_are_padded_by_their_last_vertex();
    return test::finish("contSet vertex tensor");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
