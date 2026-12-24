// test_zonotope_is_full_dim - zonotope is_full_dim: the generators span the space

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@zonotope/isFullDim.m
// PROPERTY: contSet/@zonotope/isFullDim.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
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

/// Hand-computed: full rank, rank deficient, the tolerance, no generators.
void full_dim_known(const std::string &b) {
    const Zonotope full(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    const Zonotope flat(vec({0.0, 0.0}), Tensor({{1.0, 1.0}, {2.0, 2.0}}));
    check(full.is_full_dim(), b + ": the unit square is full-dimensional");
    check(!flat.is_full_dim(), b + ": parallel generators span a line");
    const Zonotope thin(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1e-7}}));
    check(!thin.is_full_dim(1e-6), b + ": a singular value 1e-7 is zero at CORA's tol 1e-6");
    check(thin.is_full_dim(), b + ": and nonzero at the repository tolerance");
    check(thin.is_full_dim(1e-8), b + ": and nonzero at tol 1e-8");
    check(!Zonotope(vec({1.0}), Tensor::zeros({0, 1})).is_full_dim(), b + ": a point is not");

    const auto [res, basis] = flat.is_full_dim_subspace();
    check(!res, b + ": subspace: not full");
    check(basis.shape() == std::vector<int64_t>({2, 1}), b + ": a basis of the line");
    check(close(basis.abs(), std::vector<double>{std::sqrt(0.5), std::sqrt(0.5)}, 1e-12),
          b + ": the direction (1, 1) / sqrt(2)");
    const auto [res2, identity] = full.is_full_dim_subspace();
    check(res2 && close(identity, std::vector<double>{1, 0, 0, 1}, 0), b + ": full: the identity");
    // a point has an empty basis
    check(Zonotope(vec({1.0}), Tensor::zeros({0, 1})).is_full_dim_subspace().second.shape() ==
              std::vector<int64_t>({1, 0}),
          b + ": a point has an empty basis");
}

/// Stated property: a random zonotope with m >= n generators is full-dimensional, and appending
/// a combination of generators to a rank-deficient set does not change the span.
void full_dim_property(const std::string &b) {
    cora::Rng rng(8);
    check(Zonotope::generate_random(rng, 4, std::nullopt, 6).is_full_dim(), b + ": random 4 x 6");
    const Zonotope Z =
        Zonotope::generate_random(rng, 4, std::nullopt, 3); // 3 generators in 4 dimensions
    check(!Z.is_full_dim(), b + ": fewer generators than dimensions");
    const auto [res, basis] = Z.is_full_dim_subspace();
    check(!res && basis.shape() == std::vector<int64_t>({4, 3}), b + ": a basis of 3 vectors");
    // every generator lies in the span of the basis: (I - B B') G = 0
    const Tensor residual =
        Z.generators().matrix_transpose() -
        basis.matmul(basis.matrix_transpose().matmul(Z.generators().matrix_transpose()));
    check(residual.abs().max().item() < 1e-12, b + ": the generators lie in the span");
}

/// A batch and a negative tol are refused; with the checks off the result is the same.
void checks_and_their_switch() {
    const Zonotope full(vec({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}));
    check(test::raises([&] { Zonotope::stack({full, full}).is_full_dim(); }, Error::not_supported),
          "is_full_dim: a batch");
    check(test::raises([&] { full.is_full_dim(-1.0); }, Error::wrong_value),
          "is_full_dim: tol < 0");
    ChecksScope off(false);
    check(full.is_full_dim(), "is_full_dim: the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        for (const std::string check_name : {"on", "off"}) {
            const LinProgCheckScope scope(check_name);
            full_dim_known(b + ", check " + check_name);
            full_dim_property(b + ", check " + check_name);
        }
    });
    checks_and_their_switch();
    return test::finish("zonotope is_full_dim");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
