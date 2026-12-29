// priv_dual_shadow - matrices that prove a bound of a spectrahedral shadow, or that it is empty
//
// For a positive semidefinite Y with <A_l, Y> = f_l for every variable, any solution beta of
// A_0 + sum beta_l A_l psd has f' beta >= -<A_0, Y> [1]. The solver finds Y with the least
// <A_0, Y> among the Y - delta I psd: the small delta leaves room to move Y over the rationals
// until the equations hold, after which the definiteness is tested exactly by symmetric
// elimination. A larger delta is tried where it fails. All of it in units that bring the matrices
// and the cost to size 1. A row and column whose diagonal must be 0,
// because a variable without cost occurs there alone, is 0 in Y and left out.
//
// Syntax:
//           std::optional<ShadowDual> Y = priv_support_dual(S, d);
//           std::optional<ShadowDual> Y = priv_variable_dual(S, l, sign);
//           std::optional<ShadowDual> Y = priv_empty_dual(A);
//           double v = priv_support_bound(S, d, Y);
//           double v = priv_variable_bound(S, Y);
//
// Inputs:
//           S - a spectrahedral shadow
//           d - a direction (n)
//           l - the index of a variable
//           sign - 1 or -1
//           A - the matrices of the inequality, (m + 1, k, k)
//
// Outputs:
//           Y - the matrix, none without a proof: with <A_0, Y> < 0 = <A_l, Y> for the empty set
//           v - at least d'x of every point, or sign beta_l of every solution
//
// See also: priv_program, semidefprog
//
// References:
//    [1] L. Vandenberghe, S. Boyd. "Semidefinite programming", SIAM Review 38(1), 1996, pp. 49-95.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/supportFunc_.m
// CORA: contSet/@spectraShadow/representsa_.m
// CORALean: ContSet/SpectraShadow/Float/Operations/DualCertificate.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/spectra_shadow/private/priv_dual_shadow.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "global/exact_rational.h"
#include "global/priv_linprog.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Q = ExactRational;
using Qs = std::vector<Q>;
using Pair = std::pair<std::size_t, std::size_t>;

/// The values of delta that are tried, for a cost and matrices of size 1.
constexpr double kShifts[] = {0x1p-36, 0x1p-32, 0x1p-28, 0x1p-22, 0x1p-16, 0x1p-10, 0x1p-5};


// The inequality ----------------------------------------------------------------------------------

/// The matrices of the inequality on the host.
struct Matrices {
    std::vector<double> data; ///< (m + 1, k, k)
    std::size_t m = 0, k = 0; ///< the number of variables and the size

    double at(std::size_t a, std::size_t i, std::size_t j) const {
        return data[(a * k + i) * k + j];
    }

    /// The factor of the entry (i, j) = (j, i) of Y in <A_a, Y>.
    double weight(std::size_t a, const Pair &e) const {
        return e.first == e.second ? at(a, e.first, e.first)
                                   : at(a, e.first, e.second) + at(a, e.second, e.first);
    }
};

Matrices aux_matrices(const Tensor &A) {
    return {priv_host(A), std::size_t(A.size(0) - 1), std::size_t(A.size(1))};
}

/// A double about q.
double aux_near(const Q &q) { return q.sign() < 0 ? -(-q).rat_up() : q.rat_up(); }

/// The exponent e with 2^e about x; 0 for x = 0.
int aux_exponent(double x) { return x == 0.0 ? 0 : std::ilogb(x); }

/// The inequality and the cost in other units, all powers of two: D A_a D / 2^{variables_a} with
/// D = diag(2^{-rows}), and the cost f_l / 2^{variables_l + size}. A matrix Y of these is
/// 2^size D Y D of the original ones.
struct Scaled {
    Matrices A;
    Qs f;
    std::vector<int> rows; ///< per index
    int size = 0;          ///< of the cost
};

Scaled aux_scaled(Matrices A, const Qs &f) {
    Scaled s{.A = std::move(A), .f = f, .rows = {}, .size = 0};
    // every index by its diagonal entries, or by its row where they are 0
    for (std::size_t i = 0; i < s.A.k; ++i) {
        double diagonal = 0.0, row = 0.0;
        for (std::size_t a = 0; a <= s.A.m; ++a) {
            diagonal = std::max(diagonal, std::abs(s.A.at(a, i, i)));
            for (std::size_t j = 0; j < s.A.k; ++j) {
                row = std::max(row, std::abs(s.A.at(a, i, j)));
            }
        }
        s.rows.push_back(aux_exponent(diagonal > 0.0 ? diagonal : row) / 2);
    }
    // every variable by its largest entry
    double largest = 0.0;
    for (std::size_t a = 0; a <= s.A.m; ++a) {
        double entry = 0.0;
        const auto matrix = s.A.data.begin() + std::ptrdiff_t(a * s.A.k * s.A.k);
        for (std::size_t e = 0; e < s.A.k * s.A.k; ++e) {
            double &v = matrix[std::ptrdiff_t(e)];
            v = std::ldexp(v, -s.rows[e / s.A.k] - s.rows[e % s.A.k]);
            entry = std::max(entry, std::abs(v));
        }
        if (a > 0) {
            const int unit = aux_exponent(entry);
            std::for_each_n(matrix, s.A.k * s.A.k, [&](double &v) { v = std::ldexp(v, -unit); });
            s.f[a - 1] = s.f[a - 1] * Q::pow2(-unit);
            largest = std::max(largest, std::abs(aux_near(s.f[a - 1])));
        }
    }
    // the cost by its largest entry
    s.size = aux_exponent(largest);
    for (Q &q : s.f) {
        q = q * Q::pow2(-s.size);
    }
    return s;
}

/// Y in the original units.
ShadowDual aux_original(const Scaled &s, ShadowDual Y) {
    for (std::size_t i = 0; i < Y.size(); ++i) {
        for (std::size_t j = 0; j < Y.size(); ++j) {
            Y[i][j] = Y[i][j] * Q::pow2(s.size - s.rows[i] - s.rows[j]);
        }
    }
    return Y;
}

/// The indices where the matrix a, restricted to `kept`, has a diagonal entry, if it is diagonal
/// with entries of one sign; none otherwise.
std::vector<std::size_t> aux_forced(const Matrices &A, std::size_t a,
                                    const std::vector<std::size_t> &kept) {
    std::vector<std::size_t> found;
    double sign = 0.0;
    for (const std::size_t i : kept) {
        for (const std::size_t j : kept) {
            const double v = A.at(a, i, j);
            if (v == 0.0) {
                continue;
            }
            if (i != j || v * sign < 0.0) {
                return {};
            }
            sign = v;
            found.push_back(i);
        }
    }
    return found;
}

/// The indices whose rows and columns of Y need not vanish: <A_l, Y> = 0 for a matrix with entries
/// of one sign on the diagonal alone makes Y vanish there.
std::vector<std::size_t> aux_kept(const Matrices &A, const Qs &f) {
    std::vector<std::size_t> kept(A.k);
    for (std::size_t i = 0; i < A.k; ++i) {
        kept[i] = i;
    }
    // until no variable forces another index
    for (std::size_t l = 0; l < A.m;) {
        const std::vector<std::size_t> zero =
            f[l].is_zero() ? aux_forced(A, l + 1, kept) : std::vector<std::size_t>{};
        if (zero.empty()) {
            ++l;
            continue;
        }
        std::erase_if(kept, [&](std::size_t i) {
            return std::find(zero.begin(), zero.end(), i) != zero.end();
        });
        l = 0;
    }
    return kept;
}

/// The parts of the indices that nonzero entries connect.
std::vector<std::vector<std::size_t>> aux_parts(const Matrices &A, std::vector<std::size_t> left) {
    const auto connected = [&](std::size_t i, std::size_t j) {
        for (std::size_t a = 0; a <= A.m; ++a) {
            if (A.at(a, i, j) != 0.0 || A.at(a, j, i) != 0.0) {
                return true;
            }
        }
        return false;
    };
    std::vector<std::vector<std::size_t>> parts;
    while (!left.empty()) {
        std::vector<std::size_t> part{left.front()};
        left.erase(left.begin());
        // everything that an index of the part reaches
        for (std::size_t next = 0; next < part.size(); ++next) {
            for (auto it = left.begin(); it != left.end();) {
                if (connected(part[next], *it)) {
                    part.push_back(*it);
                    it = left.erase(it);
                } else {
                    ++it;
                }
            }
        }
        parts.push_back(std::move(part));
    }
    return parts;
}


// The solver --------------------------------------------------------------------------------------

/// The unknown entries of Y, those of each part, the diagonal ones first.
struct Unknowns {
    std::vector<std::vector<std::size_t>> parts;
    std::vector<Pair> entries;
};

Unknowns aux_unknowns(const Matrices &A, const std::vector<std::size_t> &kept) {
    Unknowns u{.parts = aux_parts(A, kept), .entries = {}};
    for (const std::size_t i : kept) {
        u.entries.emplace_back(i, i);
    }
    for (const std::vector<std::size_t> &part : u.parts) {
        for (std::size_t i = 0; i < part.size(); ++i) {
            for (std::size_t j = i + 1; j < part.size(); ++j) {
                u.entries.emplace_back(part[i], part[j]);
            }
        }
    }
    return u;
}

/// The matrices of the unknowns of one part, as a constraint of semidefprog.
CORA_FROM_NUMBERS SemidefBlock aux_block(const Unknowns &u, const std::vector<std::size_t> &part) {
    const std::size_t s = part.size(), n = u.entries.size();
    std::vector<double> F((n + 1) * s * s, 0.0);
    for (std::size_t e = 0; e < n; ++e) {
        const auto i = std::find(part.begin(), part.end(), u.entries[e].first) - part.begin();
        const auto j = std::find(part.begin(), part.end(), u.entries[e].second) - part.begin();
        if (std::size_t(i) < s && std::size_t(j) < s) {
            F[((e + 1) * s + std::size_t(i)) * s + std::size_t(j)] = 1.0;
            F[((e + 1) * s + std::size_t(j)) * s + std::size_t(i)] = 1.0;
        }
    }
    const Tensor like = Tensor::zeros({1});
    return {Tensor::like(like, F, {int64_t(n + 1), int64_t(s), int64_t(s)}), 0.0};
}

/// The least <A_0, P> over P psd with <A_l, P> = side_l, of trace 1 if `trace`: the entries, none
/// if it is not solved.
CORA_FROM_NUMBERS std::vector<double> aux_solve(const Matrices &A, const Unknowns &u,
                                                const std::vector<double> &side, bool trace) {
    const std::size_t n = u.entries.size();
    std::vector<double> cost, rows, sides = side;
    for (const Pair &e : u.entries) {
        cost.push_back(A.weight(0, e));
    }
    for (std::size_t l = 0; l < A.m; ++l) {
        for (const Pair &e : u.entries) {
            rows.push_back(A.weight(l + 1, e));
        }
    }
    if (trace) {
        for (const Pair &e : u.entries) {
            rows.push_back(e.first == e.second ? 1.0 : 0.0);
        }
        sides.push_back(1.0);
    }
    // the program
    const Tensor like = Tensor::zeros({1});
    SemidefProg p;
    p.n = int64_t(n);
    p.c = Tensor::like(like, cost, {p.n});
    for (const std::vector<std::size_t> &part : u.parts) {
        p.blocks.push_back(aux_block(u, part));
    }
    if (!sides.empty()) {
        p.Aeq = Tensor::like(like, rows, {int64_t(sides.size()), p.n});
        p.beq = Tensor::like(like, sides, {int64_t(sides.size())});
    }
    SemidefProgResult r = semidefprog(p);
    if (r.status != SemidefProgResult::Status::optimal) {
        return {};
    }
    return std::move(r.x);
}


// Exact -------------------------------------------------------------------------------------------

/// <A_a, Y>, exactly.
Q aux_inner(const Matrices &A, std::size_t a, const ShadowDual &Y) {
    Q sum;
    for (std::size_t i = 0; i < A.k; ++i) {
        for (std::size_t j = 0; j < A.k; ++j) {
            if (A.at(a, i, j) != 0.0 && !Y[i][j].is_zero()) {
                sum = sum + Q::from_double(A.at(a, i, j)) * Y[i][j];
            }
        }
    }
    return sum;
}

/// Y of the entries y plus delta I, moved so that <A_l, Y> = f_l; none if that has no solution or
/// is not positive semidefinite.
std::optional<ShadowDual> aux_repaired(const Matrices &A, const Unknowns &u, const Qs &f,
                                       const std::vector<double> &y, double delta) {
    ShadowDual Y(A.k, Qs(A.k));
    const auto add = [&](std::size_t e, const Q &v) {
        const auto [i, j] = u.entries[e];
        Y[i][j] = Y[i][j] + v;
        if (i != j) {
            Y[j][i] = Y[i][j];
        }
    };
    for (std::size_t e = 0; e < u.entries.size(); ++e) {
        add(e, Q::from_double(y[e] + (u.entries[e].first == u.entries[e].second ? delta : 0.0)));
    }
    // what the equations miss, met by a few entries
    std::vector<Qs> rows;
    Qs miss;
    for (std::size_t l = 0; l < A.m; ++l) {
        rows.emplace_back();
        for (const Pair &e : u.entries) {
            rows.back().push_back(Q::from_double(A.weight(l + 1, e)));
        }
        miss.push_back(f[l] - aux_inner(A, l + 1, Y));
    }
    const std::optional<Qs> move = exact_solve(rows, miss, u.entries.size());
    if (!move) {
        return std::nullopt;
    }
    for (std::size_t e = 0; e < u.entries.size(); ++e) {
        add(e, (*move)[e]);
    }
    if (exact_negative_direction(Y)) {
        return std::nullopt;
    }
    return Y;
}

/// The matrix Y with <A_l, Y> = f_l and the least <A_0, Y> up to a small share; of trace about 1 if
/// `trace`.
std::optional<ShadowDual> aux_dual(const Matrices &original, const Qs &cost, bool trace) {
    // without a cost 0 is the least value
    if (!trace && std::all_of(cost.begin(), cost.end(), [](const Q &q) { return q.is_zero(); })) {
        return ShadowDual(original.k, Qs(original.k));
    }
    const Scaled s = aux_scaled(original, cost);
    const Unknowns u = aux_unknowns(s.A, aux_kept(s.A, s.f));
    if (u.entries.empty()) {
        return std::nullopt;
    }
    for (const double delta : kShifts) {
        // the equations for Y - delta I
        std::vector<double> side;
        for (std::size_t l = 0; l < s.A.m; ++l) {
            side.push_back(aux_near(s.f[l]));
            for (const Pair &e : u.entries) {
                side[l] -= e.first == e.second ? delta * s.A.weight(l + 1, e) : 0.0;
            }
        }
        const std::vector<double> y = aux_solve(s.A, u, side, trace);
        if (y.empty()) {
            continue;
        }
        if (std::optional<ShadowDual> Y = aux_repaired(s.A, u, s.f, y, delta)) {
            return aux_original(s, std::move(*Y));
        }
    }
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The matrices ------------------------------------------------------------------------------------

std::optional<ShadowDual> priv_support_dual(const SpectraShadow &S, const std::vector<double> &d) {
    // 1. the cost -G d of the least -d'x
    const std::vector<double> G = priv_host(S.generators());
    Qs f(std::size_t(S.num_generators()));
    // 2. exactly
    for (std::size_t l = 0; l < f.size(); ++l) {
        for (std::size_t i = 0; i < d.size(); ++i) {
            f[l] = f[l] - Q::from_double(d[i]) * Q::from_double(G[l * d.size() + i]);
        }
    }
    // 3. the matrix
    return aux_dual(aux_matrices(S.A()), f, false);
}

std::optional<ShadowDual> priv_variable_dual(const SpectraShadow &S, std::size_t l, double sign) {
    // 1. the cost of the least -sign beta_l
    Qs f(std::size_t(S.num_generators()));
    f[l] = Q::from_double(-sign);
    // 2. the matrix
    return aux_dual(aux_matrices(S.A()), f, false);
}

std::optional<ShadowDual> priv_empty_dual(const Tensor &A) {
    // 1. no cost
    const Matrices M = aux_matrices(A);
    std::optional<ShadowDual> Y = aux_dual(M, Qs(M.m), true);
    // 2. a proof only with a negative value
    if (Y && aux_inner(M, 0, *Y).sign() >= 0) {
        return std::nullopt;
    }
    // 3. the matrix
    return Y;
}


// The bounds --------------------------------------------------------------------------------------

double priv_support_bound(const SpectraShadow &S, const std::vector<double> &d,
                          const ShadowDual &Y) {
    // 1. d'c + <A_0, Y>, exactly
    const std::vector<double> c = priv_host(S.c());
    Q value = aux_inner(aux_matrices(S.A()), 0, Y);
    // 2. every coordinate
    for (std::size_t i = 0; i < d.size(); ++i) {
        value = value + Q::from_double(d[i]) * Q::from_double(c[i]);
    }
    // 3. rounded up
    return 0.0 - cora::detail::priv_round_down(-value);
}

double priv_variable_bound(const SpectraShadow &S, const ShadowDual &Y) {
    // 1. <A_0, Y> rounded up
    return 0.0 - cora::detail::priv_round_down(-aux_inner(aux_matrices(S.A()), 0, Y));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
