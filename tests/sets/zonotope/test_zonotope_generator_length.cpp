// test_zonotope_generator_length - zonotope generator_length: the 2-norm of every generator

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/generatorLength.m
// PROPERTY: contSet/@zonotope/generatorLength.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed lengths, no generators, and a batch.
void lengths_known(const std::string &b) {
    const Zonotope Z(vec({7.0, 7.0}), Tensor({{3.0, 4.0}, {0.0, 2.0}, {-1.0, 0.0}}));
    const Tensor len = Z.generator_length();
    check(len.shape() == std::vector<int64_t>({1, 3}), b + ": a row, one length per generator");
    check(close(len, std::vector<double>{5, 2, 1}, 1e-14), b + ": (3,4), (0,2), (-1,0)");
    const Zonotope point(vec({1.0, 2.0}), Tensor::zeros({0, 2}));
    check(point.generator_length().shape() == std::vector<int64_t>({1, 0}), b + ": no generators");
    const Zonotope batch = Zonotope::stack({Z, Z + vec({1.0, 1.0})});
    check(batch.generator_length().shape() == std::vector<int64_t>({2, 1, 3}), b + ": a batch");
}

/// Stated property: the lengths bound every point's distance from the center,
/// |x - c|_2 <= sum of the lengths, and the support function along a unit d is at most their sum.
void lengths_bound_the_set(const std::string &b) {
    cora::Rng rng(5);
    const Zonotope Z = Zonotope::generate_random(rng, 4, std::nullopt, 6);
    const double total = Z.generator_length().sum().item();
    for (int k = 0; k < 40; ++k) {
        std::vector<double> d = test::random_direction(rng, 4);
        double norm = 0;
        for (const double x : d) {
            norm += x * x;
        }
        for (double &x : d) {
            x /= std::sqrt(norm);
        }
        const double reach = test::support(Z, d) - Z.center().data()[0] * d[0] -
                             Z.center().data()[1] * d[1] - Z.center().data()[2] * d[2] -
                             Z.center().data()[3] * d[3];
        check(reach <= total + 1e-9, b + ": the support function exceeds the sum of the lengths");
    }
}

/// A matrix zonotope: the lengths over the entries of its matrices.
void lengths_of_matrices(const std::string &b) {
    const Zonotope M = Zonotope::matrix(
        Tensor({{1.0, 2.0, 0.0}, {0.0, 1.0, 1.0}}),
        Tensor::from_data({1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 1.0}, {2, 2, 3}));
    check(close(M.generator_length(), M.stacked().generator_length(), 1e-14),
          b + ": a matrix zonotope as its stacked entries");
    check(close(M.generator_length(), std::vector<double>{std::sqrt(6.0), std::sqrt(11.0)}, 1e-14),
          b + ": the norms of the two matrices");
}

/// With the checks off the result is the same.
void checks_switch() {
    const Zonotope Z(vec({0.0, 0.0}), Tensor({{3.0, 4.0}}));
    ChecksScope off(false);
    check(close(Z.generator_length(), std::vector<double>{5}, 1e-14),
          "generator_length: checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        lengths_known(b);
        lengths_bound_the_set(b);
        lengths_of_matrices(b);
    });
    checks_switch();
    return test::finish("zonotope generator_length");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
