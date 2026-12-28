// test_road_convert_interaction_matrix - the blocks of every pair of inputs as one matrix
//
// Random blocks: every entry goes where the indices say.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/interaction/convertInteractionMatrix.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/interaction/convertInteractionMatrix.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The blocks by hand, and random ones: an entry goes where the indices say.
void aux_convert() {
    Rng rng(9);
    const int64_t uf = 2, ul = 3, xf = 3, xl = 2;
    std::vector<double> blocks(std::size_t(uf * ul * xf * xl));
    for (double &b : blocks) {
        b = rng.uniform(0.0, 1.0);
    }
    const std::vector<double> m =
        convert_interaction_matrix(Tensor::from_data(blocks, {uf, ul, xf, xl})).data();
    for (int64_t a = 0; a < uf; ++a) {
        for (int64_t b = 0; b < ul; ++b) {
            for (int64_t i = 0; i < xf; ++i) {
                for (int64_t j = 0; j < xl; ++j) {
                    check(m[(i * uf + a) * xl * ul + j * ul + b] ==
                              blocks[((a * ul + b) * xf + i) * xl + j],
                          "entry");
                }
            }
        }
    }
    check(raises([] { convert_interaction_matrix(Tensor({1.0})); }, Error::dimension_mismatch),
          "four axes");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_convert(); });
    // the same with the checks off
    ChecksScope off(false);
    check(convert_interaction_matrix(Tensor::zeros({1, 1, 2, 2})).size(0) == 2,
          "the same with the checks off");
    return test::finish("road convert_interaction_matrix");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
