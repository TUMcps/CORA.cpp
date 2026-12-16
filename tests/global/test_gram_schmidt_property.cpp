// test_gram_schmidt_property - the basis that starts with a given direction is orthonormal
//
// For seeded random directions of 1 to 8 dimensions, including axis-aligned and badly scaled ones,
// the n vectors are orthonormal (Q Q' = I, to the loss of classical Gram-Schmidt), the first is
// a / |a| and every vector of the space is the sum of its coordinates along them.

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/global/gram_schmidt

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "global/gram_schmidt.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

using namespace cora;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

double dot(const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

/// The basis of a: orthonormal, starting at a / |a|, and complete.
void check_basis(Rng &rng, const std::vector<double> &a, const std::string &what) {
    const std::vector<std::vector<double>> Q = gram_schmidt(a);
    const std::size_t n = a.size();
    check(Q.size() == n, what + ": n vectors");
    double worst = 0;
    for (std::size_t i = 0; i < Q.size(); ++i) {
        for (std::size_t j = 0; j < Q.size(); ++j) {
            worst = std::max(worst, std::abs(dot(Q[i], Q[j]) - (i == j ? 1.0 : 0.0)));
        }
    }
    check(worst < 1e-9, what + ": orthonormal, off by " + std::to_string(worst));
    const double norm = std::sqrt(dot(a, a));
    double first = 0;
    for (std::size_t i = 0; i < n; ++i) {
        first = std::max(first, std::abs(Q[0][i] - a[i] / norm));
    }
    check(first < 1e-12, what + ": the first vector is a / |a|");
    // completeness: x = sum_k (x . q_k) q_k
    const std::vector<double> x = rng.uniform(n, -3.0, 3.0);
    std::vector<double> back(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            back[i] += dot(x, Q[k]) * Q[k][i];
        }
    }
    double lost = 0;
    for (std::size_t i = 0; i < n; ++i) {
        lost = std::max(lost, std::abs(back[i] - x[i]));
    }
    check(lost < 1e-9, what + ": the basis spans the space");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    Rng rng(23);
    for (std::size_t n = 1; n <= 8; ++n) {
        for (int rep = 0; rep < 10; ++rep) {
            std::vector<double> a = rng.normal(n, 1.0);
            if (rep == 1) {
                a.assign(n, 0.0);
                a[n - 1 - std::size_t(rng.uniform(0.0, 0.99) * double(n))] = rng.uniform(-2.0, 2.0);
            } else if (rep == 2) {
                for (double &v : a) {
                    v *= 1e-6;
                }
            } else if (rep == 3) {
                a[0] *= 1e4;
            }
            check_basis(rng, a, "n = " + std::to_string(n) + ", draw " + std::to_string(rep));
        }
    }
    return test::finish("gram_schmidt property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
