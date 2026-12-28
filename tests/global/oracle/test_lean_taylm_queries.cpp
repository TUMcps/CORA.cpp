// test_lean_taylm_queries - empty, representsa and support_function of Taylor models
//
// Random boxes and zonotopes as Taylor models, points and the empty models against CORALean: the
// empty models' terms and remainder and the two verdicts. The upper and lower bound of the support
// function of these models, of their products and functions (terms of higher order, a remainder)
// and of one model, in random directions, the axes and the zero direction.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       24-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contSet/@taylm/empty.m
// ORACLE: contSet/@taylm/representsa.m
// ORACLE: contSet/@taylm/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/taylm.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/taylm/taylm.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;
namespace lean = cora::lean;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Models = std::vector<cora::sets::Taylm>;

std::vector<lean::Taylm> aux_lean(const Models &T) {
    return std::vector<lean::Taylm>(T.begin(), T.end());
}

/// The verdicts on the models against the oracle's.
void aux_queries(const Models &T) {
    for (const char *type : {"emptySet", "point"}) {
        oracle::check(cora::sets::Taylm::representsa(T, type),
                      lean::Taylm::representsa(aux_lean(T), type));
    }
}

/// Both bounds of the support function of the models in the direction d; the oracle prints -0 as 0.
void aux_support(const Models &T, const Tensor &d) {
    for (const char *type : {"upper", "lower"}) {
        oracle::check(
            cora::sets::Taylm::support_function(T, d, type) + 0.0,
            lean::Taylm::support_function(aux_lean(T), lean::Tensor(d.expand_dims(-1)), type));
    }
}

/// The bounds of the models in random directions, along the axes and in the zero direction.
void aux_supports(const Models &T, oracle::Random &rnd) {
    const auto n = int64_t(T.size());
    aux_support(T, rnd.direction(n));
    aux_support(T, rnd.direction(n));
    aux_support(T, Tensor::zeros({n}));
    for (int64_t i = 0; i < n; ++i) {
        aux_support(T, Tensor::eye(n).slice(0, i, i + 1).squeeze(0));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("taylm.representsa")) {
        return 0;
    }
    oracle::run("taylmQueries", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            aux_queries(cora::sets::Taylm::from_interval(rnd.box(n)));
            aux_queries(cora::sets::Taylm::from_zonotope(rnd.zonotope(n, 4)));
            aux_queries(cora::sets::Taylm::empty(n));
            const Tensor c = rnd.point(n);
            aux_queries(cora::sets::Taylm::from_interval(Interval(c, c)));
            // the empty models themselves
            const Models mine = cora::sets::Taylm::empty(n);
            const std::vector<lean::Taylm> theirs = lean::Taylm::empty(n);
            test::check(mine.size() == theirs.size(), "empty: n models");
            for (std::size_t i = 0; i < theirs.size() && i < mine.size(); ++i) {
                test::check(mine[i].get_coef().size() == theirs[i].terms().size(), "empty: terms");
                oracle::check(mine[i].remainder()[0], theirs[i].remainder()[0]);
                oracle::check(mine[i].remainder()[1], theirs[i].remainder()[1]);
            }
        }
    });
    oracle::run("taylm.supportFunc", [](oracle::Random &rnd) {
        for (int64_t n = 1; n <= 3; ++n) {
            const Models box = cora::sets::Taylm::from_interval(rnd.box(n));
            const Models Z = cora::sets::Taylm::from_zonotope(rnd.zonotope(n, 4));
            aux_supports(box, rnd);
            aux_supports(Z, rnd);
            // terms that several models share, higher orders and remainders
            Models curved;
            for (int64_t i = 0; i < n; ++i) {
                const cora::sets::Taylm &a = Z[std::size_t(i)], &b = Z[std::size_t((i + 1) % n)];
                curved.push_back(a.times(b).plus(a.sin()));
            }
            aux_supports(curved, rnd);
        }
    });
    return test::finish("lean taylm queries");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
