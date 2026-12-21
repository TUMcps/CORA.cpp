// test_lean_con_zonotope_programs - the linear programs of a constrained zonotope against CORALean
//
// `priv_range`, `priv_support`, `priv_is_empty` and `priv_factor_ranges` of ConZonotope run the
// certified programs (linprog_certify) of the factor polytope A x = b in the unit box, with the map
// c + G x added: the factor programs are CORALean's `polytope.boxPrograms` with `certify` at dtype
// nearest (the costs G'd and the offset d'c summed in CORA.cpp's order), bit for bit, a bound that
// is not proved infinite. The sets are random with constraints that a factor vector satisfies,
// without constraints, and empty (a constraint no factor in the unit box meets); the directions are
// random, an axis and zero. A result is the oracle's up to the sign of a zero.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       17-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ORACLE: coracpp/conZonotope/factor_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "oracle_testing.h"
#include "sets/con_zonotope/private/priv.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::oracle::check;
using test::oracle::Random;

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

const double kInf = std::numeric_limits<double>::infinity();

/// A bound of CORA.cpp against the oracle's: the same where the oracle proves one, else infinite
/// toward the side it bounds.
void aux_bound(double mine, const std::optional<double> &theirs, bool upper,
               const std::string &what) {
    test::check(theirs ? mine == *theirs : (mine == (upper ? kInf : -kInf) || std::isnan(mine)),
                "conZonotope programs: " + what);
}

/// The cost G'd and the offset d'c, summed as CORA.cpp's priv_linear_programs does.
std::pair<std::vector<double>, double> aux_cost(const HostConZonotope &H,
                                                const std::vector<double> &d) {
    std::vector<double> f(std::size_t(H.m), 0.0);
    double offset = 0.0;
    for (int64_t i = 0; i < H.n; ++i) {
        for (int64_t j = 0; j < H.m; ++j) {
            f[std::size_t(j)] += d[std::size_t(i)] * H.G[std::size_t(i * H.m + j)];
        }
        offset += d[std::size_t(i)] * H.c[std::size_t(i)];
    }
    return {f, offset};
}

/// The set against the oracle's certified programs, for three directions.
void aux_agree(Random &rnd, const ConZonotope &cz) {
    const HostConZonotope H = priv_host_con_zonotope(cz);
    // 1. the factor polytope on the wire, the unit box
    lean::HalfspaceData P;
    P.n = H.m;
    P.Ae = aux_rows(H.A(), H.m);
    P.be = H.b();
    const std::vector<double> lb(std::size_t(H.m), -1.0), ub(std::size_t(H.m), 1.0);
    // 2. the directions: random, an axis, zero; their costs
    std::vector<std::vector<double>> directions = {rnd.direction(H.n).data(),
                                                   std::vector<double>(std::size_t(H.n), 0.0),
                                                   std::vector<double>(std::size_t(H.n), 0.0)};
    directions[2][0] = 1.0;
    std::vector<std::vector<double>> costs;
    costs.reserve(directions.size());
    for (const auto &d : directions) {
        costs.push_back(aux_cost(H, d).first);
    }
    const lean::CertifiedBoxPrograms theirs = lean::box_programs_certified(P, lb, ub, costs);
    // 3. emptiness and the range of every factor
    const bool empty = priv_is_empty(H);
    check(empty, theirs.empty == true);
    const auto ranges = priv_factor_ranges(H);
    for (std::size_t j = 0; j < ranges.first.size(); ++j) {
        aux_bound(ranges.first[j], theirs.bounds[j].lower, false, "a factor range");
        aux_bound(ranges.second[j], theirs.bounds[j].upper, true, "a factor range");
    }
    // 4. per direction the range and the support, the offset added in CORA.cpp's order
    for (std::size_t i = 0; i < directions.size(); ++i) {
        const double offset = aux_cost(H, directions[i]).second;
        const auto range = priv_range(H, directions[i]);
        check(!range.has_value(), empty);
        if (range) {
            const auto lo = theirs.ranges[i].lower, hi = theirs.ranges[i].upper;
            aux_bound(range->first, lo ? std::optional(offset + *lo) : std::nullopt, false,
                      "a range");
            aux_bound(range->second, hi ? std::optional(offset + *hi) : std::nullopt, true,
                      "a range");
        }
        const auto support = priv_support(H, directions[i]);
        check(!support.has_value(), empty);
        if (support) {
            const auto v = theirs.maximum_values[i];
            aux_bound(support->value, v ? std::optional(offset + *v) : std::nullopt, true,
                      "a support");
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
