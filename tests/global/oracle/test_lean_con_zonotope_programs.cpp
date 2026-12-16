// test_lean_con_zonotope_programs - the linear programs of a constrained zonotope against CORALean
//
// `priv_range`, `priv_support`, `priv_is_empty` and `priv_factor_ranges` of ConZonotope (the
// programs of the factor polytope A x = b in the unit box with the map c + G x added) are
// CORALean's `factorRangeFloat`, `factorSupportFloat`, `factorIsEmptyFloat` and
// `factorRangesFloat` at dtype nearest, bit for bit. The sets are random with constraints that a
// factor vector satisfies, without constraints, and empty (a constraint no factor in the unit box
// meets); the directions are random, an axis and zero. A result is the oracle's up to the sign of a
// zero and of a NaN (the wire has neither).

// Authors:       Claude Sonnet 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/conZonotope/factor_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope_programs.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "oracle_testing.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::check;
using test::oracle::Random;
using test::oracle::without_negative_zero;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows (each of `cols` numbers) of the row-major values.
std::vector<std::vector<double>> aux_rows(const std::vector<double> &values, int64_t cols) {
    std::vector<std::vector<double>> rows;
    for (std::size_t k = 0; k + std::size_t(cols) <= values.size() && cols > 0;
         k += std::size_t(cols)) {
        rows.emplace_back(values.begin() + std::ptrdiff_t(k),
                          values.begin() + std::ptrdiff_t(k) + cols);
    }
    return rows;
}

/// The set against the oracle's programs, for three directions.
void aux_agree(Random &rnd, const ConZonotope &cz) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    // 1. the set on the wire
    lean::ConZonotopeData Z;
    Z.n = H.n;
    Z.m = H.m;
    Z.c = H.c;
    Z.G = aux_rows(H.G, H.m);
    Z.A = aux_rows(H.A(), H.m);
    Z.b = H.b();
    // 2. the directions: random, an axis, zero
    std::vector<std::vector<double>> directions = {rnd.direction(H.n).data(),
                                                   std::vector<double>(std::size_t(H.n), 0.0),
                                                   std::vector<double>(std::size_t(H.n), 0.0)};
    directions[2][0] = 1.0;
    const lean::ConZonotopePrograms theirs = lean::con_zonotope_programs(Z, directions);
    // 3. emptiness and the range of every factor
    check(priv_is_empty(H), theirs.is_empty);
    const auto ranges = priv_factor_ranges(H);
    check(without_negative_zero(ranges.first), without_negative_zero(theirs.factor_ranges.first));
    check(without_negative_zero(ranges.second), without_negative_zero(theirs.factor_ranges.second));
    // 4. per direction the range and the support
    for (std::size_t i = 0; i < directions.size(); ++i) {
        const auto range = priv_range(H, directions[i]);
        check(range.has_value(), theirs.directions[i].range.has_value());
        if (range && theirs.directions[i].range) {
            check(without_negative_zero({range->first, range->second}),
                  without_negative_zero(
                      {theirs.directions[i].range->first, theirs.directions[i].range->second}));
        }
        const auto support = priv_support(H, directions[i]);
        check(support.has_value(), theirs.directions[i].support.has_value());
        if (support && theirs.directions[i].support) {
            check(without_negative_zero({support->value}),
                  without_negative_zero({theirs.directions[i].support->first}));
            check(without_negative_zero(support->point),
                  without_negative_zero(theirs.directions[i].support->second));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("conZonotope.factorPrograms", [](Random &rnd) {
        // 1. random sets with constraints, without constraints
        for (const int64_t n : {1, 2, 3}) {
            for (const int64_t m : {2, 4, 6}) {
                aux_agree(rnd, rnd.con_zonotope(n, m, 1));
                aux_agree(rnd, rnd.con_zonotope(n, m, 2));
                aux_agree(rnd, ConZonotope(rnd.point(n), rnd.matrix(n, m).matrix_transpose()));
            }
        }
        // 2. empty: the constraint x_1 = 5 has no factor vector in the unit box
        aux_agree(rnd, ConZonotope(rnd.point(2), rnd.matrix(2, 3).matrix_transpose(),
                                   Tensor::from_data({1.0, 0.0, 0.0}, {1, 3}),
                                   Tensor::from_data({5.0}, {1})));
    });
    return test::finish("lean con_zonotope programs");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
