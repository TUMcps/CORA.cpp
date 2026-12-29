// priv_program - the programs over the points of a spectrahedral shadow
//
// The inequality is split into the blocks of its sparsity pattern. A diagonal entry that is 0 for
// all variables forces its row to 0 (equalities), a block of size 1 is a row, and two opposite
// rows are an equality. Without a larger block the program is linear; else semidefprog solves it,
// and the dual value is lowered by the residual of the multipliers times the size of the point.
//
// Syntax:
//           ShadowOptimum r = priv_minimize(A, lp);
//           ShadowSupport s = priv_support(S, d);
//           std::optional<std::vector<double>> beta = priv_feasible(S);
//
// Inputs:
//           A - the matrices of the inequality, (m + 1, k, k)
//           lp - the cost and the rows in (beta, further variables)
//           S - a spectrahedral shadow
//           d - a direction (n)
//
// Outputs:
//           r - the status, the point and the values of the program
//           s - the largest d'x over S and where it is taken
//           beta - variables that solve the inequality, none for the empty set
//
// See also: cora/global/semidefprog.h, cora/global/linprog.h

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/private/priv_findFeasiblePointSpectrahedron.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "sets/spectra_shadow/private/priv_program.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/semidefprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/polytope/private/priv.h"
#include "sets/spectra_shadow/private/priv_dual_shadow.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Status = ShadowOptimum::Status;
using Indices = std::vector<std::size_t>;

constexpr double kInf = std::numeric_limits<double>::infinity();


// The split ---------------------------------------------------------------------------------------

/// The matrices of the inequality on the host.
struct Inequality {
    std::vector<double> data; ///< (m + 1, k, k)
    std::size_t m = 0, k = 0; ///< the number of variables and the size

    /// The entry (i, j) of the matrix a.
    double at(std::size_t a, std::size_t i, std::size_t j) const {
        return data[(a * k + i) * k + j];
    }

    /// Whether the entry (i, j) is 0 for all values of the variables.
    bool zero(std::size_t i, std::size_t j) const {
        std::size_t a = 0;
        while (a <= m && at(a, i, j) == 0.0) {
            ++a;
        }
        return a > m;
    }
};

/// The sets of indices that the nonzero entries connect.
std::vector<Indices> aux_components(const Inequality &A, const Indices &of) {
    std::vector<Indices> parts;
    std::set<std::size_t> left(of.begin(), of.end());
    while (!left.empty()) {
        Indices part = {*left.begin()};
        left.erase(left.begin());
        for (std::size_t next = 0; next < part.size(); ++next) {
            for (auto it = left.begin(); it != left.end();) {
                if (A.zero(part[next], *it)) {
                    ++it;
                } else {
                    part.push_back(*it);
                    it = left.erase(it);
                }
            }
        }
        std::sort(part.begin(), part.end());
        parts.push_back(part);
    }
    return parts;
}

/// The rows a'beta <= b and a'beta = b of the split, and the blocks that are left.
struct Split {
    std::vector<std::pair<std::vector<double>, double>> rows, equalities; ///< (a, b)
    std::vector<Indices> blocks;                                          ///< of size 2 and more
};

/// The row b - a'beta = entry (i, j).
std::pair<std::vector<double>, double> aux_row(const Inequality &A, std::size_t i, std::size_t j) {
    std::vector<double> a(A.m);
    for (std::size_t v = 0; v < A.m; ++v) {
        a[v] = -A.at(v + 1, i, j);
    }
    return {a, A.at(0, i, j)};
}

/// The inequality as rows, equalities and blocks.
Split aux_split(const Inequality &A) {
    Split out;
    Indices all(A.k);
    for (std::size_t i = 0; i < A.k; ++i) {
        all[i] = i;
    }
    std::vector<Indices> work = aux_components(A, all);
    // one connected part after the other
    while (!work.empty()) {
        Indices part = work.back();
        work.pop_back();
        if (part.size() == 1) {
            out.rows.push_back(aux_row(A, part[0], part[0]));
            continue;
        }
        // a zero on the diagonal: the rest of its row must vanish
        const auto zero =
            std::find_if(part.begin(), part.end(), [&](std::size_t i) { return A.zero(i, i); });
        if (zero == part.end()) {
            out.blocks.push_back(part);
            continue;
        }
        const std::size_t i = *zero;
        part.erase(zero);
        for (const std::size_t j : part) {
            if (!A.zero(i, j)) {
                out.equalities.push_back(aux_row(A, i, j));
            }
        }
        // what is left of the part, split again
        for (const Indices &smaller : aux_components(A, part)) {
            work.push_back(smaller);
        }
    }
    return out;
}

/// Turns two opposite rows into an equality and drops the rows without a variable that hold; false
/// if one cannot, which is kept.
bool aux_tidy(Split &s) {
    // the rows kept, by their coefficients and side, to find the opposite one
    std::map<std::pair<std::vector<double>, double>, std::size_t> seen;
    std::vector<std::pair<std::vector<double>, double>> rows;
    std::vector<bool> paired;
    bool holds = true;
    // rows without a variable, and pairs
    for (const auto &[a, b] : s.rows) {
        if (std::all_of(a.begin(), a.end(), [](double v) { return v == 0.0; })) {
            if (b < 0.0) {
                holds = false;
                rows.emplace_back(a, b);
                paired.push_back(false);
            }
            continue;
        }
        std::pair<std::vector<double>, double> opposite = {a, 0.0 - b};
        for (double &v : opposite.first) {
            v = 0.0 - v;
        }
        // an opposite row seen before makes an equality
        const auto found = seen.find(opposite);
        if (found != seen.end() && !paired[found->second]) {
            paired[found->second] = true;
            s.equalities.push_back(opposite);
            continue;
        }
        seen[{a, b}] = rows.size();
        rows.emplace_back(a, b);
        paired.push_back(false);
    }
    s.rows.clear();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (!paired[i]) {
            s.rows.push_back(rows[i]);
        }
    }
    return holds;
}

/// Appends the rows to (matrix, side), with zeros for the further variables.
void aux_append(const std::vector<std::pair<std::vector<double>, double>> &rows, std::size_t n,
                std::vector<double> &matrix, std::vector<double> &side) {
    for (const auto &[a, b] : rows) {
        matrix.insert(matrix.end(), a.begin(), a.end());
        matrix.resize(matrix.size() + (n - a.size()), 0.0);
        side.push_back(b);
    }
}


// The programs ------------------------------------------------------------------------------------

/// The answer of linprog.
ShadowOptimum aux_linear(const LinProg &lp) {
    const LinProgResult r = linprog(lp);
    ShadowOptimum out;
    if (linprog_checked() && r.status == LinProgResult::Status::infeasible && !r.empty) {
        CORA_FAIL(Error::solver_issue,
                  std::string("the shadow seems to be empty, but there is no proof of it"));
    }
    if (r.empty || r.status == LinProgResult::Status::infeasible) {
        return out;
    }
    if (r.status == LinProgResult::Status::unbounded) {
        out.status = Status::unbounded;
        return out;
    }
    // a point, its cost and the bound
    out.status = Status::optimal;
    out.x = r.x;
    out.value = r.fval;
    out.lower = r.lower;
    out.dual_eq = r.dual_eq;
    return out;
}


// The semidefinite programs -----------------------------------------------------------------------

/// The semidefinite program of the blocks and the rows of lp, all in lp.n variables.
CORA_FROM_NUMBERS SemidefProg aux_program(const Inequality &A, const std::vector<Indices> &blocks,
                                          const LinProg &lp) {
    // the cost, then every block as the matrices of its indices
    SemidefProg p;
    p.n = lp.n;
    const Tensor like = Tensor::zeros({1});
    p.c = Tensor::like(like, lp.f, {p.n});
    for (const Indices &part : blocks) {
        const std::size_t s = part.size();
        std::vector<double> F(std::size_t(p.n + 1) * s * s, 0.0);
        for (std::size_t a = 0; a <= A.m; ++a) {
            for (std::size_t i = 0; i < s; ++i) {
                for (std::size_t j = 0; j < s; ++j) {
                    F[(a * s + i) * s + j] = A.at(a, part[i], part[j]);
                }
            }
        }
        p.blocks.push_back({Tensor::like(like, F, {p.n + 1, int64_t(s), int64_t(s)}), 0.0});
    }
    // the rows and the equalities of lp
    if (!lp.bineq.empty()) {
        const auto rows = int64_t(lp.bineq.size());
        p.Aineq = Tensor::like(like, lp.Aineq, {rows, p.n});
        p.bineq = Tensor::like(like, lp.bineq, {rows});
    }
    if (!lp.beq.empty()) {
        const auto rows = int64_t(lp.beq.size());
        p.Aeq = Tensor::like(like, lp.Aeq, {rows, p.n});
        p.beq = Tensor::like(like, lp.beq, {rows});
    }
    return p;
}

/// The residual cost - sum <F_i, Z> + Aineq' lambda + Aeq' mu of the multipliers, per variable,
/// times 1 + |x_i|: what the dual value may be off.
double aux_slack(const Inequality &A, const std::vector<Indices> &blocks, const LinProg &lp,
                 const SemidefProgResult &r) {
    std::vector<double> residual = lp.f;
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        const Indices &part = blocks[b];
        const std::size_t s = part.size();
        for (std::size_t v = 0; v < A.m; ++v) {
            for (std::size_t i = 0; i < s; ++i) {
                for (std::size_t j = 0; j < s; ++j) {
                    residual[v] -= A.at(v + 1, part[i], part[j]) * r.dual_blocks[b][i * s + j];
                }
            }
        }
    }
    const std::size_t n = std::size_t(lp.n);
    for (std::size_t v = 0; v < n; ++v) {
        for (std::size_t i = 0; i < r.dual_ineq.size(); ++i) {
            residual[v] += lp.Aineq[i * n + v] * r.dual_ineq[i];
        }
        for (std::size_t i = 0; i < r.dual_eq.size(); ++i) {
            residual[v] += lp.Aeq[i * n + v] * r.dual_eq[i];
        }
    }
    double slack = 0.0;
    for (std::size_t v = 0; v < n; ++v) {
        slack += std::abs(residual[v]) * (1.0 + std::abs(r.x[v]));
    }
    return slack;
}


// The second try ----------------------------------------------------------------------------------

/// The variables that occur once, on a diagonal with a positive sign, and neither in the cost nor
/// in a row: as the free t of a convex hull, which the solver lets grow without end.
std::vector<std::size_t> aux_loose(const Inequality &A, const LinProg &lp) {
    std::vector<std::size_t> loose;
    const std::size_t n = std::size_t(lp.n);
    // a variable is loose by its one entry and no row
    for (std::size_t v = 0; v < A.m; ++v) {
        std::size_t entries = 0;
        bool positive = false;
        for (std::size_t i = 0; i < A.k; ++i) {
            for (std::size_t j = 0; j < A.k; ++j) {
                if (A.at(v + 1, i, j) != 0.0) {
                    ++entries;
                    positive = i == j && A.at(v + 1, i, j) > 0.0;
                }
            }
        }
        bool in_row = lp.f[v] != 0.0;
        for (std::size_t r = 0; r < lp.bineq.size(); ++r) {
            in_row = in_row || lp.Aineq[r * n + v] != 0.0;
        }
        for (std::size_t r = 0; r < lp.beq.size(); ++r) {
            in_row = in_row || lp.Aeq[r * n + v] != 0.0;
        }
        if (entries == 1 && positive && !in_row) {
            loose.push_back(v);
        }
    }
    return loose;
}

/// Whether the cost falls without end: a direction r that solves the inequality without A_0 and
/// the rows without their sides, with f'r < 0, from a point that is there.
CORA_FROM_NUMBERS bool aux_falls(const Inequality &A, LinProg lp) {
    if (std::all_of(lp.f.begin(), lp.f.end(), [](double v) { return v == 0.0; })) {
        return false;
    }
    LinProg feasible = lp;
    feasible.f.assign(lp.f.size(), 0.0);
    std::fill(lp.bineq.begin(), lp.bineq.end(), 0.0);
    std::fill(lp.beq.begin(), lp.beq.end(), 0.0);
    // the directions in the box [-1, 1]
    const std::size_t n = std::size_t(lp.n);
    for (std::size_t i = 0; i < 2 * n; ++i) {
        lp.Aineq.resize(lp.Aineq.size() + n, 0.0);
        lp.Aineq[lp.Aineq.size() - n + i % n] = i < n ? 1.0 : -1.0;
        lp.bineq.push_back(1.0);
    }
    // the inequality without A_0
    std::vector<double> homogeneous = A.data;
    std::fill(homogeneous.begin(), homogeneous.begin() + std::ptrdiff_t(A.k * A.k), 0.0);
    const Tensor like = Tensor::zeros({1});
    const Shape shape = {int64_t(A.m + 1), int64_t(A.k), int64_t(A.k)};
    // a direction of less cost, and a point to start from
    const ShadowOptimum ray = priv_minimize(Tensor::like(like, homogeneous, shape), lp);
    double size = 0.0;
    for (const double v : lp.f) {
        size = std::max(size, std::abs(v));
    }
    return ray.status == Status::optimal && ray.value < -numerics::kShadowRay * size &&
           priv_minimize(Tensor::like(like, A.data, shape), feasible).status == Status::optimal;
}

/// The answer of semidefprog. Without one, once more with a small cost on the loose variables,
/// which the lower bound pays for.
ShadowOptimum aux_semidefinite(const Inequality &A, const std::vector<Indices> &blocks,
                               const LinProg &lp) {
    // the program as it is
    LinProg priced = lp;
    SemidefProgResult r = semidefprog(aux_program(A, blocks, priced));
    const std::vector<std::size_t> loose = aux_loose(A, lp);
    if (r.status == SemidefProgResult::Status::not_solved && !loose.empty()) {
        for (const std::size_t v : loose) {
            priced.f[v] = numerics::kShadowPrice;
        }
        r = semidefprog(aux_program(A, blocks, priced));
    }
    // the answer by its status
    ShadowOptimum out;
    if (r.status == SemidefProgResult::Status::infeasible) {
        return out;
    }
    if (r.status == SemidefProgResult::Status::unbounded ||
        (r.status != SemidefProgResult::Status::optimal && aux_falls(A, lp))) {
        out.status = Status::unbounded;
        return out;
    }
    if (r.status != SemidefProgResult::Status::optimal) {
        CORA_FAIL(Error::solver_issue,
                  std::string("the semidefinite program of the shadow was not solved; a set "
                              "without interior points in its matrix inequality may have this"));
    }
    out.status = Status::optimal;
    // the bound less what the multipliers may be off, and the price paid
    out.x = r.x;
    double price = 0.0;
    for (const std::size_t v : loose) {
        price += priced.f[v] * std::abs(r.x[v]);
    }
    std::size_t at = 0;
    for (const double v : r.x) {
        out.value += lp.f[at++] * v;
    }
    out.lower = std::min(r.dual, r.fval) - aux_slack(A, blocks, priced, r) - price;
    out.dual_eq = r.dual_eq;
    return out;
}

/// The program of the largest d'x, the cost -(G d)' beta, and the constant d' c.
std::pair<LinProg, double> aux_support_program(const SpectraShadow &S,
                                               const std::vector<double> &d) {
    const std::vector<double> c = priv_host(S.c()), G = priv_host(S.generators());
    const std::size_t n = c.size(), m = std::size_t(S.num_generators());
    LinProg lp;
    lp.n = int(m);
    lp.f.assign(m, 0.0);
    double offset = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        offset += d[i] * c[i];
        for (std::size_t j = 0; j < m; ++j) {
            lp.f[j] -= G[j * n + i] * d[i];
        }
    }
    return {lp, offset};
}

/// The program of the distance t of p from a point of the shadow: +-(c + G' beta - p) <= t.
LinProg aux_distance_program(const SpectraShadow &S, const std::vector<double> &p) {
    const std::vector<double> c = priv_host(S.c()), G = priv_host(S.generators());
    const std::size_t n = c.size(), m = std::size_t(S.num_generators());
    LinProg lp;
    lp.n = int(m + 1);
    lp.f.assign(m + 1, 0.0);
    lp.f[m] = 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (const double sign : {1.0, -1.0}) {
            for (std::size_t j = 0; j < m; ++j) {
                lp.Aineq.push_back(sign * G[j * n + i]);
            }
            lp.Aineq.push_back(-1.0);
            lp.bineq.push_back(sign * (p[i] - c[i]));
        }
    }
    return lp;
}


// Checked programs --------------------------------------------------------------------------------

/// The rows a and their sides b, one list each.
void aux_unzip(std::vector<std::pair<std::vector<double>, double>> &rows, Rows &A, Row &b) {
    for (auto &[a, side] : rows) {
        A.push_back(std::move(a));
        b.push_back(side);
    }
}

/// The rows one after the other.
std::vector<double> aux_flat(const Rows &A) {
    std::vector<double> flat;
    for (const Row &a : A) {
        flat.insert(flat.end(), a.begin(), a.end());
    }
    return flat;
}

/// The largest d'x over a shadow of linear rows, checked: G d and d'c exact, the
/// bound rounded once.
ShadowSupport aux_support_proved(const SpectraShadow &S, const ShadowRows &rows,
                                 const std::vector<double> &d) {
    // the cost is that of -d
    std::vector<double> negated = d;
    for (double &v : negated) {
        v = -v;
    }
    const LinProgResult r =
        linprog(priv_shadow_program(rows), priv_host(S.generators().matrix_transpose()),
                priv_host(S.c()), {negated})
            .front();
    if (r.empty) {
        return {-kInf, {}, {}};
    }
    // a point only where the solver has one
    if (r.status != LinProgResult::Status::optimal) {
        return {-r.lower, {}, {}};
    }
    return {-r.lower, priv_point(S, r.x), r.x};
}

/// Raises unless the inequality is proved to have no solution.
void aux_require_empty(const SpectraShadow &S) {
    if (!priv_empty_dual(S.A())) {
        CORA_FAIL(Error::solver_issue,
                  std::string("the shadow seems to be empty, but there is no proof of it"));
    }
}

/// The largest d'x over a shadow with semidefinite blocks, checked: the solver's point, and the
/// bound that a matrix over the rationals proves; infinite without one.
ShadowSupport aux_support_dual(const SpectraShadow &S, const std::vector<double> &d) {
    const ShadowOptimum r = priv_minimize(S.A(), aux_support_program(S, d).first);
    if (r.status == Status::infeasible) {
        aux_require_empty(S);
        return {-kInf, {}, {}};
    }
    if (r.status == Status::unbounded) {
        return {kInf, {}, {}};
    }
    const std::optional<ShadowDual> Y = priv_support_dual(S, d);
    return {Y ? priv_support_bound(S, d, *Y) : kInf, priv_point(S, r.x), r.x};
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<double> priv_host(const Tensor &t) {
    // 1. no gradient through a program
    if (t.requires_grad()) {
        CORA_FAIL(Error::not_supported,
                  std::string("the programs of a spectrahedral shadow have no gradient; detach"));
    }
    // 2. the numbers
    return t.data();
}

ShadowRows priv_shadow_rows(const Tensor &A) {
    // 1. the inequality on the host, split into rows and blocks
    const Inequality matrices{priv_host(A), std::size_t(A.size(0) - 1), std::size_t(A.size(1))};
    Split split = aux_split(matrices);
    // 2. opposite rows as equalities
    aux_tidy(split);
    // 3. the inequalities
    HostH H;
    H.n = int64_t(matrices.m);
    aux_unzip(split.rows, H.A, H.b);
    // 4. the equalities, and whether these are all
    aux_unzip(split.equalities, H.Ae, H.be);
    return {std::move(H), split.blocks.empty()};
}

LinProg priv_shadow_program(const ShadowRows &rows) {
    // 1. the variables
    LinProg lp;
    lp.n = int(rows.H.n);
    // 2. the sides
    lp.bineq = rows.H.b;
    lp.beq = rows.H.be;
    // 3. the rows one after the other
    lp.Aineq = aux_flat(rows.H.A);
    lp.Aeq = aux_flat(rows.H.Ae);
    return lp;
}

ShadowOptimum priv_minimize(const Tensor &A, LinProg lp) {
    // 1. the inequality on the host, split into rows and blocks
    const Inequality matrices{priv_host(A), std::size_t(A.size(0) - 1), std::size_t(A.size(1))};
    Split split = aux_split(matrices);
    // 2. a row without a variable that fails: no point
    if (!aux_tidy(split) && !(linprog_checked() && split.blocks.empty() && matrices.m > 0)) {
        return {};
    }
    // 3. the rows behind those of lp
    aux_append(split.rows, std::size_t(lp.n), lp.Aineq, lp.bineq);
    aux_append(split.equalities, std::size_t(lp.n), lp.Aeq, lp.beq);
    // 4. without a variable, the rows that are left hold
    if (lp.n == 0 && split.blocks.empty()) {
        return {Status::optimal, {}, 0.0, 0.0, {}};
    }
    // 5. linear or semidefinite
    return split.blocks.empty() ? aux_linear(lp) : aux_semidefinite(matrices, split.blocks, lp);
}

ShadowOptimum priv_shadow_nearest(const SpectraShadow &S, const std::vector<double> &p) {
    // 1. the least t over (beta, t)
    return priv_minimize(S.A(), aux_distance_program(S, p));
}

std::vector<double> priv_point(const SpectraShadow &S, const std::vector<double> &beta) {
    // 1. c + G' beta
    std::vector<double> x = priv_host(S.c());
    const std::vector<double> G = priv_host(S.generators());
    // 2. plus every variable times its generator
    for (std::size_t j = 0; j < beta.size() && j < std::size_t(S.num_generators()); ++j) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] += G[j * x.size() + i] * beta[j];
        }
    }
    // 3. the point
    return x;
}

ShadowSupport priv_support(const SpectraShadow &S, const std::vector<double> &d) {
    // 1. checked: the proved bound, by the rows or by a matrix
    if (linprog_checked() && S.num_generators() > 0) {
        const ShadowRows rows = priv_shadow_rows(S.A());
        return rows.linear ? aux_support_proved(S, rows, d) : aux_support_dual(S, d);
    }
    // 2. else the cost and the constant of d'x
    const auto [lp, offset] = aux_support_program(S, d);
    // 3. the program
    const ShadowOptimum r = priv_minimize(S.A(), lp);
    // 4. no point, or no largest value
    if (r.status != Status::optimal) {
        return {r.status == Status::infeasible ? -kInf : kInf, {}, {}};
    }
    // 5. the bound and the point
    return {offset - r.lower, priv_point(S, r.x), r.x};
}

std::optional<std::vector<double>> priv_feasible(const SpectraShadow &S) {
    // 1. a program without a cost
    LinProg lp;
    lp.n = int(S.num_generators());
    lp.f.assign(std::size_t(lp.n), 0.0);
    // 2. solved
    const ShadowOptimum r = priv_minimize(S.A(), lp);
    // 3. checked, no solution needs a proof, which linear rows have
    if (r.status == Status::infeasible && linprog_checked() && !priv_shadow_rows(S.A()).linear) {
        aux_require_empty(S);
    }
    // 4. the variables, if there are any
    return r.status == Status::optimal ? std::optional<std::vector<double>>(r.x) : std::nullopt;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
