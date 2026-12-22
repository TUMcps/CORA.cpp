// priv_linear_programs - the checked linear programs of a polytope: support values, emptiness
//
// The box and boundedness are programs too. The programs whose answers are the solver's verdicts
// (Chebyshev center, hulls of points, the check before an enumeration) are in
// priv_solver_programs.cpp.
//
// The support values, the box, emptiness and boundedness are what an exact check of the solver's
// answers proves (linprog_certify): a support value is a bound (+-Inf where none is proved), the
// set is empty only by a Farkas certificate and bounded only where every coordinate has both
// bounds. Without the check (linprog_checked: the default off the lean backend) all answers are the
// solver's, within its tolerance.
//
// Syntax:
//           Support s = priv_support(H, direction, true);
//           bool empty = priv_is_empty(H);
//           bool bounded = priv_is_bounded(H);
//
// Inputs:
//           H - a single polytope in halfspace form
//
// Outputs:
//           R - the optimum, whether the set has a point or is bounded, its box
//
// See also: priv_solver_programs, priv_compact, priv_vertices, linprog

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger, Adrian Kulmburg
// CORA: contSet/@polytope/private/priv_supportFunc.m
// CORA: contSet/@polytope/private/priv_representsa_emptySet.m
// CORALean: Global/LinProg/Certify/Theorems/CertifySound.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tolerance.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

/// The rows row-major.
std::vector<double> aux_flatten(const Rows &rows) {
    std::vector<double> flat;
    for (const Row &row : rows) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

/// The program over the polytope H, free variables, without a cost.
LinProg aux_program(const HostH &H) {
    LinProg lp;
    lp.n = int(H.n);
    lp.Aineq = aux_flatten(H.A);
    lp.bineq = H.b;
    lp.Aeq = aux_flatten(H.Ae);
    lp.beq = H.be;
    return lp;
}

/// The certificates of the costs over the polytope H.
std::vector<LinProgCertificate> aux_certify(const HostH &H, const std::vector<Row> &costs) {
    return linprog_certify(aux_program(H), costs);
}

/// The unit costs of both ends of every coordinate: e_j, then -e_j.
std::vector<Row> aux_unit_costs(int64_t n) {
    std::vector<Row> costs;
    for (int64_t j = 0; j < n; ++j) {
        Row e(std::size_t(n), 0.0);
        e[std::size_t(j)] = 1.0;
        costs.push_back(e);
        e[std::size_t(j)] = -1.0;
        costs.push_back(e);
    }
    return costs;
}

/// Whether a row 0 <= b or 0 = b cannot hold (the row has only zeros; a row near zero proves
/// nothing).
bool aux_infeasible_zero_row(const HostH &H) {
    const auto zero_row = [](const Row &a) {
        return std::all_of(a.begin(), a.end(), [](double x) { return x == 0.0; });
    };
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (zero_row(H.A[i]) && H.b[i] < 0.0) {
            return true;
        }
    }
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (zero_row(H.Ae[i]) && H.be[i] != 0.0) {
            return true;
        }
    }
    return false;
}

/// The answer for an unbounded set: the value is the infinity of the direction.
Support aux_unbounded(bool upper) {
    Support s;
    s.status = Support::Status::unbounded;
    s.value = upper ? kInf : -kInf;
    return s;
}

/// The objective of the program: the direction, negated for the maximum.
Row aux_objective(const Row &direction, bool upper) {
    Row f = direction;
    if (upper) {
        for (double &x : f) {
            x = -x;
        }
    }
    return f;
}

/// The support value from the certificate of the program min f'x: the proved lower bound (negated
/// for the maximum) and the solver's point, +-Inf for a set proved empty, or +-Inf where no bound
/// is proved, with the solver's point or the point at infinity along the improving direction.
Support aux_support_of(const LinProgCertificate &q, const Row &f, bool upper) {
    Support s;
    if (q.lower) {
        s.status = Support::Status::optimal;
        s.value = upper ? -*q.lower : *q.lower;
        s.x = q.solved.x;
    } else if (q.empty) {
        s.status = Support::Status::infeasible;
        s.value = upper ? -kInf : kInf;
    } else {
        s.status = Support::Status::unbounded;
        s.value = upper ? kInf : -kInf;
        s.x = q.solved.x;
        // without the solver's point: the point at infinity along the improving direction
        if (s.x.empty()) {
            s.x.resize(f.size());
            for (std::size_t i = 0; i < f.size(); ++i) {
                s.x[i] = f[i] > 0 ? -kInf : (f[i] < 0 ? kInf : 0.0);
            }
        }
    }
    return s;
}

/// Whether a one-dimensional set is empty, by its vertices.
bool aux_empty_1d(const HostH &H) {
    bool empty = false;
    priv_vertices_1d(H, empty);
    return empty;
}


// Boundedness -------------------------------------------------------------------------------------

/// Whether every coordinate has a proved bound at both ends; a set proved empty is bounded.
bool aux_bounds_proved(const HostH &H) {
    const std::vector<LinProgCertificate> qs = aux_certify(H, aux_unit_costs(H.n));
    return std::all_of(qs.begin(), qs.end(),
                       [](const LinProgCertificate &q) { return q.lower.has_value() || q.empty; });
}

/// The bounds of every coordinate from the certificates of e_j and -e_j: the lower bound of e_j'x
/// and the negated one of -e_j'x, +-Inf where none is proved.
std::pair<Row, Row> aux_box_of(const std::vector<LinProgCertificate> &qs, int64_t n) {
    Row lower(std::size_t(n), -kInf), upper(std::size_t(n), kInf);
    for (std::size_t j = 0; j < std::size_t(n); ++j) {
        if (qs[2 * j].lower) {
            lower[j] = *qs[2 * j].lower;
        }
        if (qs[2 * j + 1].lower) {
            upper[j] = -*qs[2 * j + 1].lower;
        }
    }
    return {lower, upper};
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Boundedness -------------------------------------------------------------------------------------

bool priv_bounded_1d(const HostH &H) {
    // 1. the vertices of the set
    bool empty = false;
    const Row v = priv_vertices_1d(H, empty);
    // 2. none of them infinite
    return std::none_of(v.begin(), v.end(), [](double x) { return std::isinf(x); });
}

bool priv_all_restricted(const HostH &H) {
    // 1. every coordinate has a nonzero entry in some row
    for (int64_t j = 0; j < H.n; ++j) {
        bool restricted = false;
        for (const Row &a : H.A) {
            restricted = restricted || a[j] != 0.0;
        }
        for (const Row &a : H.Ae) {
            restricted = restricted || a[j] != 0.0;
        }
        if (!restricted) {
            return false;
        }
    }
    // 2. all are restricted
    return true;
}


// Support values ----------------------------------------------------------------------------------

Support priv_support(const HostH &H, const Row &direction, bool upper) {
    // 1. without any constraint the set is R^n
    if (H.A.empty() && H.Ae.empty()) {
        return aux_unbounded(upper);
    }
    // 2. the objective of the program: the direction, negated for the maximum
    const Row f = aux_objective(direction, upper);
    // 3. the program min f'x over the polytope, its answer checked
    const LinProgCertificate q = aux_certify(H, {f}).front();
    // 4. the bound proved, or the infinity of an empty set or of no bound
    return aux_support_of(q, f, upper);
}


// Emptiness and boundedness -----------------------------------------------------------------------

bool priv_is_empty(const HostH &H) {
    // 1. in 1D the vertices tell
    if (H.n == 1) {
        return aux_empty_1d(H);
    }
    // 2. without rows the set is R^n
    if (H.b.empty() && H.be.empty()) {
        return false;
    }
    // 3. a row 0 <= b with b < 0 or 0 = b with b != 0 has no solution
    if (aux_infeasible_zero_row(H)) {
        return true;
    }
    // 4. without coordinates the rows are trivial
    if (H.n == 0) {
        return false;
    }
    // 5. else a Farkas certificate of the program with the zero objective
    return aux_certify(H, {Row(std::size_t(H.n), 0.0)}).front().empty;
}

bool priv_is_bounded(const HostH &H) {
    // 1. in 1D no vertex is infinite
    if (H.n == 1) {
        return priv_bounded_1d(H);
    }
    // 2. a coordinate that no row restricts is free
    if (!priv_all_restricted(H)) {
        return false;
    }
    // 3. every coordinate has a proved bound at both ends
    return aux_bounds_proved(H);
}

std::optional<std::pair<Row, Row>> priv_box_bounds(const HostH &H) {
    // 1. the programs of both ends of every coordinate, checked (they share phase 1)
    const std::vector<LinProgCertificate> qs = aux_certify(H, aux_unit_costs(H.n));
    // 2. a set proved empty has no box
    if (std::any_of(qs.begin(), qs.end(), [](const LinProgCertificate &q) { return q.empty; })) {
        return std::nullopt;
    }
    // 3. the proved bounds, +-Inf where none is proved
    return aux_box_of(qs, H.n);
}


} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
