// test_lean_zonotope_set_operations - abs, box, cart_prod, compact and more against CORALean
//
// abs, box, cart_prod, compact, constraints_satisfied, enclose, convex_hull, contains and
// dominant_directions of Zonotope against the CORALean oracle. The check of a containment witness
// (priv_contains_zonotope) runs in directed rounding on every backend, so it is compared at
// binary64, the sound type, answer by answer: with the oracle's own witness for any two sets, and
// with given ones, right and wrong, through zonotope.reduceUnderApprox, which takes H and answers
// with the candidate exactly if containsZonotope accepts it.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// ORACLE: contSet/@zonotope/abs.m
// ORACLE: contSet/@zonotope/box.m
// ORACLE: contSet/@zonotope/cartProd_.m
// ORACLE: contSet/@zonotope/compact_.m
// ORACLE: contSet/@zonotope/constrSat.m
// ORACLE: contSet/@zonotope/contains_.m
// ORACLE: contSet/@zonotope/convHull_.m
// ORACLE: contSet/@zonotope/dominantDirections.m
// ORACLE: contSet/@zonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/scalar_interval.h"
#include "oracle_testing.h"
#include "sets/zonotope/private/priv.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The columns of an (n, k) matrix as a sorted list, so that two matrices with the same columns in
/// another order compare equal.
std::vector<std::vector<double>> aux_sorted_columns(const std::vector<double> &data, int64_t n,
                                                    int64_t k) {
    std::vector<std::vector<double>> columns(k, std::vector<double>(n));
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            columns[j][i] = data[i * k + j];
        }
    }
    std::sort(columns.begin(), columns.end());
    return columns;
}

/// enclose and convex_hull: CORA lists the generators (G+G2)/2, (c-c2)/2, (G-G2)/2, CORALean's
/// linComb (G+G2)/2, (G-G2)/2, (c-c2)/2: the same center and the same generators, in another order.
void aux_check_same_generators(const Zonotope &mine, const lean::Zonotope &theirs) {
    const Zonotope other = theirs.gather().first;
    const int64_t n = mine.dim(), m = mine.nr_generators();
    test::check(other.nr_generators() == m, oracle::op_name() + ": generator count");
    test::check(oracle::agree(oracle::op_name() + ".c", mine.center().expand_dims(-1),
                              other.center().expand_dims(-1)),
                oracle::op_name() + ": the same center");
    test::check(aux_sorted_columns(mine.generators().matrix_transpose().data(), n, m) ==
                    aux_sorted_columns(other.generators().matrix_transpose().data(), n, m),
                oracle::op_name() + ": the same generators, in another order");
}


// The witness check -------------------------------------------------------------------------------

/// CORALean's Zonotope.rightInvCandidate of the generators of Z (n x h): G'(G G')^-1 by an
/// elimination without pivoting, (h x n) row-major, in directed rounding.
std::vector<double> aux_candidate(const HostZonotope &Z) {
    using namespace cora::detail;
    const int64_t n = Z.n, h = Z.m;
    // 1. the Gram matrix and the identity beside it
    std::vector<double> A(std::size_t(n * n)), B(std::size_t(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        B[i * n + i] = 1.0;
        for (int64_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int64_t l = h; l-- > 0;) {
                sum = add_up(mul_up(Z.G[i * h + l], Z.G[j * h + l]), sum);
            }
            A[i * n + j] = sum;
        }
    }
    // 2. row k to a unit pivot, then cleared from every other row
    for (int64_t k = 0; k < n; ++k) {
        const std::vector<double> A0 = A, B0 = B;
        const double p = A0[k * n + k];
        for (int64_t i = 0; i < n; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                const double a = div_down(A0[k * n + j], p), b = div_down(B0[k * n + j], p);
                const double f = A0[i * n + k];
                A[i * n + j] = i == k ? a : sub_down(A0[i * n + j], mul_up(f, a));
                B[i * n + j] = i == k ? b : sub_down(B0[i * n + j], mul_up(f, b));
            }
        }
    }
    // 3. the generators times the inverse
    std::vector<double> H;
    for (int64_t j = 0; j < h; ++j) {
        for (int64_t i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int64_t l = n; l-- > 0;) {
                sum = add_up(mul_up(Z.G[l * h + j], B[l * n + i]), sum);
            }
            H.push_back(sum);
        }
    }
    return H;
}

/// The oracle's answer whether the zonotope with the center of Z and the generators Gr lies in Z by
/// the witness H.
bool aux_oracle_accepts(const Zonotope &Z, const Tensor &Gr, const std::vector<double> &H) {
    const Tensor witness = Tensor::from_data(H, {Z.nr_generators(), Z.dim()});
    const auto res = lean::ask("zonotope.reduceUnderApprox", {{"Z", lean::Zonotope(Z)},
                                                              {"Gr", lean::Tensor(Gr)},
                                                              {"H", lean::Tensor(witness)}})
                         .get<std::optional<lean::Zonotope>>("Z");
    // refused: the center alone, or nothing
    return res && res->gather().first.nr_generators() > 0;
}

/// Any two sets by the witness that the oracle forms itself: copies of Z of scales around one,
/// moved by up to a tenth of a generator; the numbers of true and false answers.
std::pair<int, int> aux_check_own_witness(oracle::Random &rnd) {
    const lean::DTypeScope dtype("binary64");
    int accepted = 0, refused = 0;
    for (const auto &[n, m] : {std::pair{1, 1}, {2, 2}, {2, 3}, {3, 5}, {4, 4}, {5, 8}}) {
        for (const double factor :
             {0.0, 0.2, 0.5, 0.9, 1 - 1e-6, 1 - 1e-12, 1 - 1e-14, 1 - 1e-15, 1.0, 1 + 1e-15, 2.0}) {
            for (const double shift : {0.0, 1e-13, 0.1}) {
                const Zonotope Z = rnd.zonotope(n, m);
                const Zonotope S(Z.center() + Z.generators().slice(0, 0, 1).squeeze(0) * shift,
                                 Z.generators() * factor);
                const HostZonotope outer = priv_host_zonotope(Z);
                const bool mine =
                    priv_contains_zonotope(outer, priv_host_zonotope(S), aux_candidate(outer));
                const auto theirs = lean::Zonotope(Z).contains(lean::Zonotope(S));
                test::check(theirs.value == mine,
                            "contains: the check at factor " + std::to_string(factor));
                // what the oracle proves, the method finds too
                test::check(!theirs.value || Z.contains(S, "approx:st"),
                            "contains: approx finds what the oracle proves");
                ++(mine ? accepted : refused);
            }
        }
    }
    return {accepted, refused};
}

/// Given witnesses: the oracle's own one, slightly and grossly wrong, of zeros and too large, for
/// sets inside, touching and outside.
std::pair<int, int> aux_check_given_witness(oracle::Random &rnd) {
    const lean::DTypeScope dtype("binary64");
    int accepted = 0, refused = 0;
    for (const auto &[n, m] : {std::pair{2, 2}, {2, 4}, {3, 5}}) {
        const Zonotope Z = rnd.zonotope(n, m);
        const HostZonotope outer = priv_host_zonotope(Z);
        const std::vector<double> H = aux_candidate(outer);
        for (const double factor : {0.3, 1 - 1e-12, 1.0, 1.5}) {
            for (const double error : {0.0, 1e-16, 1e-13, 1e-9, 1e-4, 0.02, 0.1, 0.5, 1e6, -1.0}) {
                // every entry off by the relative error, with the sign of a checkerboard; -1: zeros
                std::vector<double> wrong = H;
                for (std::size_t i = 0; i < wrong.size(); ++i) {
                    wrong[i] = error < 0 ? 0.0 : wrong[i] * (1 + (i % 2 == 0 ? error : -error));
                }
                const Zonotope S(Z.center(), Z.generators() * factor);
                const Tensor Gr = S.generators().matrix_transpose();
                const bool mine = priv_contains_zonotope(outer, priv_host_zonotope(S), wrong);
                test::check(mine == aux_oracle_accepts(Z, Gr, wrong),
                            "contains: a witness off by " + std::to_string(error));
                test::check(!mine || factor < 1.0, "contains: no witness proves a false claim");
                ++(mine ? accepted : refused);
            }
        }
    }
    return {accepted, refused};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    const std::vector<std::pair<int, int>> sizes{{2, 3}, {5, 30}, {20, 200}};
    oracle::run("zonotope.abs", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(Z.abs(), lean::Zonotope(Z).abs());
        }
    });
    oracle::run("zonotope.box", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            oracle::check(Z.box().interval(), lean::Zonotope(Z).interval());
        }
    });
    oracle::run("zonotope.cartProd", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n + 1, m + 2);
            // Cartesian products
            oracle::check(Z.cart_prod(Z2), lean::Zonotope(Z).cart_prod(lean::Zonotope(Z2)));
        }
    });
    oracle::run("zonotope.compact", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            const Tensor &G = Z.generators().matrix_transpose();
            // a generator of zeros in the middle and at the end
            const Tensor zero = G.slice(-1, 0, 1).zeros_like();
            const Zonotope Zz = Zonotope(
                Z.center(), (Tensor::concat({G.slice(-1, 0, 2), zero, G.slice(-1, 2, m), zero}, -1))
                                .matrix_transpose());
            oracle::check(Zz.compact("zeros", 0.0), lean::Zonotope(Zz).compact("zeros", 0.0));
        }
    });
    oracle::run("zonotope.constrSat", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m);
            // constraints just above and just below the support of Z
            const Tensor C = rnd.matrix(3, n);
            const Tensor sup = Z.linear_map(C).interval().sup();
            for (const double margin : {1e-3, -1e-3}) {
                // d (k); the oracle takes CORA's column
                const Tensor d = sup + margin;
                oracle::check(Z.constraints_satisfied(C, d),
                              lean::Zonotope(Z).constr_sat(C, d.expand_dims(-1)));
            }
        }
    });
    oracle::run("zonotope.enclose", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            // enclose
            aux_check_same_generators(Z.enclose(Z2), lean::Zonotope(Z).enclose(lean::Zonotope(Z2)));
        }
    });
    oracle::run("zonotope.convHull", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : sizes) {
            const Zonotope Z = rnd.zonotope(n, m), Z2 = rnd.zonotope(n, m);
            aux_check_same_generators(Z.convex_hull(Z2),
                                      lean::Zonotope(Z).convex_hull(lean::Zonotope(Z2)));
        }
    });
    oracle::run("zonotope.contains", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 5}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            // half of Z about its center is in Z, one and a half times is not
            const Zonotope inner = Zonotope(Z.center(), Z.generators() * 0.5);
            const Zonotope outer = Zonotope(Z.center(), Z.generators() * 1.5);
            // both answers agree with the oracle
            oracle::check(Z.contains(inner, "approx:st"),
                          lean::Zonotope(Z).contains(lean::Zonotope(inner)));
            oracle::check(Z.contains(outer, "approx:st"),
                          lean::Zonotope(Z).contains(lean::Zonotope(outer)));
        }
        // points on rays from the center as point zonotopes: the oracle's test is sufficient
        for (const auto &[n, m] : {std::pair{2, 3}, {5, 8}, {6, 40}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const std::vector<double> c = Z.center().data();
            for (const double factor : {0.3, 0.9, 0.999, 1.001, 1.5, 4.0}) {
                // the point on the ray through the boundary at that factor
                const std::vector<double> b = Z.boundary_point(rnd.direction(n)).data();
                std::vector<double> p(n);
                for (int64_t i = 0; i < n; ++i) {
                    p[i] = c[i] + factor * (b[i] - c[i]);
                }
                const Tensor point = Tensor::like(Z.center(), p, {n});
                const auto theirs = lean::Zonotope(Z).contains(
                    lean::Zonotope(Zonotope(point, point.zeros_like({1, n}))));
                const bool mine = Z.contains(point).all();
                // agreeing where the oracle can decide (well inside, outside)
                if (factor == 0.3 || factor > 1.0) {
                    oracle::check(mine, theirs);
                } else {
                    // near the boundary it proves nothing that is not inside
                    test::check(!theirs.value || mine,
                                "contains: a point the oracle proves is inside");
                    test::check(mine == (factor < 1.0), "contains: near the boundary, on its side");
                }
            }
        }
    });
    oracle::run("zonotope.contains", [](oracle::Random &rnd) {
        // both answers occur, so the comparison says something
        const auto [accepted, refused] = aux_check_own_witness(rnd);
        test::check(accepted > 20 && refused > 20, "contains: both answers with the own witness");
    });
    oracle::run("zonotope.reduceUnderApprox", [](oracle::Random &rnd) {
        const auto [accepted, refused] = aux_check_given_witness(rnd);
        test::check(accepted > 10 && refused > 10, "contains: both answers with given witnesses");
    });
    oracle::run("zonotope.dominantDirections", [&](oracle::Random &rnd) {
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 9}, {4, 12}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const auto theirs = lean::Zonotope(Z).dominant_directions();
            test::check(theirs.has_value(), "dominantDirections: the oracle found directions");
            test::check(aux_sorted_columns(Z.dominant_directions().data(), n, n) ==
                            aux_sorted_columns(theirs->gather().data(), n, n),
                        "dominantDirections: the same generators");
        }
    });
    return test::finish("lean zonotope set operations");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
