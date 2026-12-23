// test_neural_network_floor_line - the line of floor encloses floor on random ranges

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/floor_line

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "nn/neural_network/private/priv_layers.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// |floor(t) - offset| <= radius for t at the ends and inside of ranges of many widths.
void floor_stays_within_the_radius(const std::string &b) {
    Rng rng(17);
    std::vector<double> lo, hi;
    for (const double scale : {0.1, 1.0, 10.0, 1e6}) {
        for (int i = 0; i < 50; ++i) {
            const double l = rng.uniform(-scale, scale);
            lo.push_back(l);
            hi.push_back(l + rng.uniform(0.0, scale));
        }
    }
    const int64_t n = int64_t(lo.size());
    const PrivLine line = priv_floor_line(Tensor::from_data(lo, {n}), Tensor::from_data(hi, {n}));
    const std::vector<double> s = line.slope.data(), o = line.offset.data(), r = line.radius.data();
    bool inside = true;
    for (std::size_t i = 0; i < lo.size(); ++i) {
        for (int k = 0; k <= 20; ++k) {
            const double t = k == 20 ? hi[i] : lo[i] + (hi[i] - lo[i]) * k / 20.0;
            inside = inside && s[i] == 0.0 && std::abs(std::floor(t) - o[i]) <= r[i];
        }
    }
    check(inside, b + ": floor inside its line");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(floor_stays_within_the_radius);
    return test::finish("neural_network floor line");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
