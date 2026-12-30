// test_lean_specification_inverse - the inverse of unsafe sets against CORALean
//
// For two or more unsafe polytopes, the unsafe sets of CORA.cpp's inverse are the oracle's
// specification.inverse, bit for bit and in order: one opposite halfspace of every set, a cell left
// out only where the oracle certifies by Farkas that it is empty
// (Specification.inverseCells_cover: a point beyond every set lies in a cell, and every cell is
// beyond every set). H-polytopes without equalities; the other cases of inverse convert only.

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: specification/@specification/inverse.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random box as a polytope, or with `skew` a random simplex-like polytope of n + 1 rows.
Polytope aux_set(oracle::Random &rnd, int64_t n, bool skew) {
    const int64_t m = skew ? n + 1 : 2 * n;
    std::vector<double> A(static_cast<std::size_t>(m * n), 0.0), b;
    for (int64_t j = 0; j < n; ++j) {
        const double c = rnd.uniform(-2.0, 2.0), r = rnd.uniform(0.2, 1.5);
        if (skew) {
            A[std::size_t(j * n + j)] = -rnd.uniform(0.5, 2.0);
            A[std::size_t(n * n + j)] = rnd.uniform(0.5, 2.0);
            b.push_back(r - c);
        } else {
            A[std::size_t(j * n + j)] = 1;
            A[std::size_t((n + j) * n + j)] = -1;
            b.push_back(c + r);
        }
    }
    for (int64_t j = 0; j < (skew ? 1 : n); ++j) {
        b.push_back(skew ? rnd.uniform(0.5, 3.0) : rnd.uniform(-1.0, 2.0));
    }
    return {Tensor::from_data(A, {m, n}), Tensor::from_data(b, {m})};
}

void aux_inverse(oracle::Random &rnd) {
    std::size_t cells = 0, products = 0; // the cells returned and the products taken
    for (int trial = 0; trial < 12; ++trial) {
        const int64_t n = 1 + trial % 3;
        const int sets = 2 + trial % 2;
        std::vector<Specification> specs;
        std::size_t product = 1;
        std::vector<Polytope> polytopes;
        for (int k = 0; k < sets; ++k) {
            polytopes.push_back(aux_set(rnd, n, (trial + k) % 3 == 0));
            product *= std::size_t(polytopes.back().A().size(0));
            specs.push_back(Specification::unsafe_set(polytopes.back()));
        }
        const std::vector<Specification> mine = inverse(specs);
        const lean::Reply reply =
            lean::ask("specification.inverse",
                      {{"sets", std::vector<lean::Polytope>(polytopes.begin(), polytopes.end())},
                       {"n", n},
                       {"eps", lean::Tensor::encode(std::numeric_limits<double>::epsilon())}});
        const std::vector<lean::Reply> theirs = reply.list("cells");
        test::check(mine.size() == theirs.size(), "inverse: the count of cells");
        for (std::size_t k = 0; k < mine.size() && k < theirs.size(); ++k) {
            const Polytope &P = mine[k].set().as<Polytope>();
            // the oracle has one zero: -0 of the negation is added away
            oracle::check("inverse: A", P.A() + 0.0, theirs[k].get<lean::Tensor>("A"));
            oracle::check("inverse: b", P.b(), theirs[k].get<lean::Tensor>("b"));
        }
        cells += mine.size();
        products += product;
    }
    test::check(cells > 0 && cells < products, "inverse: some cells are empty and some are not");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("specification.inverse")) {
        return test::finish("lean specification inverse");
    }
    oracle::run("specification.inverse", aux_inverse);
    return test::finish("lean specification inverse");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
