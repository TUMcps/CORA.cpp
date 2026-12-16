// test_within_tol_property - the tolerance comparison against its definition on random numbers
//
// On seeded random pairs of numbers and tensors: within_tol is symmetric, it agrees with the
// definition |a - b| <= tol absolutely or relative to the smaller magnitude, a number is within
// every tolerance of itself, the tensor form is the entry-wise number form (a mask of 0 and 1), and
// equal infinities agree while an infinity and a finite number do not.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/within_tol

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/within_tol.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

using namespace cora;
using test::check;


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(40);
    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (int rep = 0; rep < 400; ++rep) {
        const double scale = std::pow(10.0, rng.uniform(-6.0, 6.0));
        const double a = rng.uniform(-1.0, 1.0) * scale,
                     tol = std::pow(10.0, rng.uniform(-9.0, -1.0));
        // a partner at a relative, an absolute or a far distance
        const double b = rep % 3 == 0
                             ? a * (1 + rng.uniform(-2.0, 2.0) * tol)
                             : (rep % 3 == 1 ? a + rng.uniform(-2.0, 2.0) * tol : a + scale);
        const bool within = within_tol(a, b, tol);
        const double gap = std::abs(a - b), smaller = std::min(std::abs(a), std::abs(b));
        check(within == (gap <= tol || gap <= tol * smaller),
              "within_tol is the definition: absolute or relative to the smaller");
        check(within == within_tol(b, a, tol), "within_tol is symmetric");
        check(within_tol(a, a, tol) && within_tol(a, a),
              "a number is within the tolerance of itself");
        // a larger tolerance accepts what a smaller one does
        check(!within || within_tol(a, b, tol * 10), "within_tol is monotone in the tolerance");
    }
    check(within_tol(kInf, kInf, 1e-9) && within_tol(-kInf, -kInf, 1e-9) &&
              !within_tol(kInf, -kInf, 1e-9) && !within_tol(kInf, 1e300, 1e-9),
          "infinities agree only with themselves");
    // the tensor form is the number form entry by entry
    for (int rep = 0; rep < 10; ++rep) {
        const std::vector<double> x = rng.uniform(12, -2.0, 2.0);
        std::vector<double> y(x);
        for (size_t i = 0; i < y.size(); ++i) {
            y[i] += (i % 3 == 0 ? 0.0 : (i % 3 == 1 ? 1e-12 : 0.5));
        }
        const std::vector<double> mask =
            within_tol(Tensor::from_data(x, {3, 4}), Tensor::from_data(y, {3, 4}), 1e-9).data();
        bool entrywise = mask.size() == x.size();
        for (size_t i = 0; entrywise && i < x.size(); ++i) {
            entrywise = mask[i] == (within_tol(x[i], y[i], 1e-9) ? 1.0 : 0.0);
        }
        check(entrywise, "the tensor form is the number form entry by entry");
    }
    return test::finish("within_tol property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
