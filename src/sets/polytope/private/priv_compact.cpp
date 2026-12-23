// priv_compact - the removal of redundant halfspaces of a polytope on the host
//
// The compactions that keep the set (zero rows, opposite pairs) are in priv_compact_rows.cpp.
// Of two dimensions or more, a row is left out only if it is proved to follow from the rows that
// stay, without a tolerance; else it stays. The normalized and snapped rows and a set found empty
// within the tolerance are outside that proof.
//
// The function returns true if the set is found to be empty (H is then cleared).
//
// Syntax:
//           priv_normalize_rows(H);
//           bool empty = priv_compact_all(H, tol, minimal);
//
// Inputs:
//           H - a single polytope in halfspace form
//           tol - the tolerance of "is zero" and "is aligned"
//
// Outputs:
//           H - without rows 0 <= b, aligned rows and rows that no point needs
//
// See also: Polytope::compact, priv_compact_rows, priv_linear_programs

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: contSet/@polytope/private/priv_normalizeConstraints.m
// CORA: contSet/@polytope/private/priv_compact_alignedIneq.m
// CORA: contSet/@polytope/private/priv_compact_alignedEq.m
// CORA: contSet/@polytope/private/priv_compact_1D.m
// CORA: contSet/@polytope/private/priv_compact_2D.m
// CORA: contSet/@polytope/private/priv_compact_nD.m
// CORA: contSet/@polytope/private/priv_compact_all.m
// CORALean: Global/LinProg/Certify/Operations/KeepRowsCertified.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "sets/polytope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kPi = 3.14159265358979323846;

/// Whether x is zero up to MATLAB's default of withinTol, eps.
bool aux_zero(double x) { return within_tol(x, 0.0, machine_eps()); }

/// Whether the two numbers agree up to MATLAB's default of withinTol, eps.
bool aux_same(double a, double b) { return within_tol(a, b, machine_eps()); }


// Small helpers -----------------------------------------------------------------------------------

/// The row with every sign changed.
Row aux_negated(const Row &row) {
    Row out = row;
    for (double &a : out) {
        a = -a;
    }
    return out;
}

/// The rank of the 2 x 2 matrix with the columns u and v, by MATLAB's tolerance
/// max(size) eps(largest singular value).
int aux_rank_2x2(const Row &u, const Row &v) {
    const double det = u[0] * v[1] - u[1] * v[0];
    const double frobenius = u[0] * u[0] + u[1] * u[1] + v[0] * v[0] + v[1] * v[1];
    const double s1 = std::sqrt(
        (frobenius + std::sqrt(std::max(frobenius * frobenius - 4.0 * det * det, 0.0))) / 2.0);
    if (s1 == 0.0) {
        return 0;
    }
    const double s2 = std::abs(det) / s1;
    const double singular = 2.0 * (std::nextafter(s1, HUGE_VAL) - s1);
    return (s1 > singular ? 1 : 0) + (s2 > singular ? 1 : 0);
}

/// Whether the rows i and j of the sorted matrix are equal up to a sum of absolute differences
/// below tol.
bool aux_equal_rows(const Row &a, const Row &b, double tol) {
    double sum = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        sum += std::abs(a[k] - b[k]);
    }
    return sum < tol;
}


// 2D ----------------------------------------------------------------------------------------------

/// Whether the angle from alpha to beta (degrees in [-180, 180]) is at least 180.
bool aux_angles_too_large(double alpha, double beta) {
    alpha += 180.0;
    beta += 180.0;
    const double shifted = beta + (360.0 - alpha);
    return shifted - 360.0 * std::floor(shifted / 360.0) >= 180.0;
}

/// The next triple of indices, wrapping at the end of the list.
void aux_increment(std::size_t &start, std::size_t &middle, std::size_t &end, std::size_t count) {
    start = middle;
    middle = end;
    end = end + 1 < count ? end + 1 : 0;
}

/// The rows of two normalized halfspaces: parallel ones keep the smaller offset, anti-parallel
/// ones that miss each other are empty; true if empty.
bool aux_two_halfspaces(HostH &H, double tol) {
    const double dot = priv_dot(H.A[0], H.A[1]);
    if (aux_same(dot, 1.0)) {
        const std::size_t keep = H.b[1] < H.b[0] ? 1 : 0;
        H.A = {H.A[keep]};
        H.b = {H.b[keep]};
        return false;
    }
    return aux_same(dot, -1.0) && -H.b[1] > H.b[0] && !within_tol(-H.b[1], H.b[0], tol);
}


// Rows by angle -----------------------------------------------------------------------------------

/// The normalized rows ordered by angle, and the angles in degrees.
std::vector<double> aux_sort_by_angle(HostH &H) {
    std::vector<double> angles(H.A.size());
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        angles[i] = std::atan2(H.A[i][1], H.A[i][0]) * 180.0 / kPi;
    }
    std::vector<std::size_t> order(H.A.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return angles[a] < angles[b]; });
    Rows A(H.A.size());
    Row b(H.A.size()), sorted(H.A.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        A[i] = H.A[order[i]];
        b[i] = H.b[order[i]];
        sorted[i] = angles[order[i]];
    }
    H.A = A;
    H.b = b;
    return sorted;
}

/// Drops the parallel rows of the angle-ordered rows, keeping the smallest offset of each group.
void aux_remove_parallel(HostH &H, std::vector<double> &angles) {
    const std::size_t count = H.A.size();
    std::vector<bool> kept(count, true), unchecked(count, true);
    std::size_t start = count - 1, end = 0;
    while (std::find(unchecked.begin(), unchecked.end(), true) != unchecked.end()) {
        if (unchecked[start] && aux_same(priv_dot(H.A[start], H.A[end]), 1.0)) {
            // the parallel group of the start row: keep its smallest offset
            std::vector<bool> parallel(count);
            std::size_t best = count;
            for (std::size_t k = 0; k < count; ++k) {
                parallel[k] = aux_same(priv_dot(H.A[start], H.A[k]), 1.0);
                if (parallel[k] && (best == count || H.b[k] < H.b[best])) {
                    best = k;
                }
            }
            for (std::size_t k = 0; k < count; ++k) {
                if (parallel[k]) {
                    kept[k] = false;
                    unchecked[k] = false;
                }
            }
            kept[best] = true;
        }
        unchecked[start] = false;
        start = end;
        ++end;
    }
    H.A = priv_select(H.A, kept);
    H.b = priv_select(H.b, kept);
    angles = priv_select(angles, kept);
}


// nD ----------------------------------------------------------------------------------------------

/// The products of all pairs of the rows: dot[i][j] = rows[i] . rows[j].
Rows aux_gram(const Rows &rows) {
    Rows dot(rows.size(), Row(rows.size()));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (std::size_t j = 0; j < rows.size(); ++j) {
            dot[i][j] = priv_dot(rows[i], rows[j]);
        }
    }
    return dot;
}

/// The rows that are aligned with the row i (same normal up to eps), by the products `dot`.
std::vector<bool> aux_aligned(const Rows &rows, const Rows &dot, std::size_t i) {
    std::vector<bool> aligned(rows.size(), true);
    for (std::size_t j = 0; j < rows.size(); ++j) {
        for (std::size_t k = 0; k < rows[i].size(); ++k) {
            if (!aux_zero(rows[i][k] - dot[j][i] * rows[i][k])) {
                aligned[j] = false;
            }
        }
    }
    return aligned;
}

/// Drops the aligned rows with the larger offsets and marks the rows orthogonal to all others as
/// irredundant; returns the marks of the rows that are left.
std::vector<bool> aux_irredundant(HostH &H) {
    const std::size_t count = H.A.size();
    const Rows dot = aux_gram(H.A);
    std::vector<bool> irredundant(count, false), redundant(count, false);
    for (std::size_t i = 0; i < count; ++i) {
        const std::vector<bool> aligned = aux_aligned(H.A, dot, i);
        if (std::count(aligned.begin(), aligned.end(), true) > 1) {
            double smallest = HUGE_VAL;
            for (std::size_t j = 0; j < count; ++j) {
                if (aligned[j]) {
                    smallest = std::min(smallest, H.b[j]);
                }
            }
            for (std::size_t j = 0; j < count; ++j) {
                if (aligned[j] && H.b[j] != smallest) {
                    redundant[j] = true;
                }
            }
        }
        // orthogonal to all the rows that are not aligned with it (or anti-parallel)
        bool orthogonal = true;
        for (std::size_t j = 0; j < count; ++j) {
            if (!aligned[j] && !aux_zero(dot[j][i])) {
                orthogonal = false;
            }
        }
        if (orthogonal) {
            irredundant[i] = true;
        }
    }
    std::vector<bool> keep(count);
    for (std::size_t i = 0; i < count; ++i) {
        keep[i] = !redundant[i];
    }
    H.A = priv_select(H.A, keep);
    H.b = priv_select(H.b, keep);
    return priv_select(irredundant, keep);
}

/// Divides the row by the divisor.
void aux_divide(Row &row, double divisor) {
    for (double &a : row) {
        a /= divisor;
    }
}

/// The rows sorted as MATLAB's sortrows does: ascending by the first column, then the second, and
/// so on; ties keep their order. The offsets go along.
struct SortedRows {
    Rows A;
    Row b;
};

SortedRows aux_sort_rows(const HostH &H) {
    const std::size_t count = H.A.size();
    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) { return H.A[a] < H.A[b]; });
    SortedRows out{Rows(count), Row(count)};
    for (std::size_t i = 0; i < count; ++i) {
        out.A[i] = H.A[order[i]];
        out.b[i] = H.b[order[i]];
    }
    return out;
}

/// Runs of equal rows (up to tol) give one row with the smallest offset of the run.
SortedRows aux_merge_runs(const SortedRows &in, double tol) {
    const Rows &A = in.A;
    const Row &b = in.b;
    const std::size_t count = A.size();
    SortedRows out;
    std::size_t counter = 0;
    while (counter + 1 < count) {
        if (aux_equal_rows(A[counter], A[counter + 1], tol)) {
            const Row &a = A[counter];
            double smallest = std::min(b[counter], b[counter + 1]);
            counter += 2;
            while (counter < count && aux_equal_rows(A[counter], a, tol)) {
                smallest = std::min(smallest, b[counter]);
                ++counter;
            }
            out.A.push_back(a);
            out.b.push_back(smallest);
        } else {
            // a row of its own
            out.A.push_back(A[counter]);
            out.b.push_back(b[counter]);
            ++counter;
        }
    }
    // the last row, if the loop stopped in front of it
    if (count > 0 && counter == count - 1) {
        out.A.push_back(A.back());
        out.b.push_back(b.back());
    }
    return out;
}

/// Merges the equalities aligned with equality i (it is irredundant): they must agree in the
/// offset, else no point satisfies both (true); the others become redundant.
bool aux_merge_aligned(const HostH &H, const Rows &dot, std::size_t i,
                       std::vector<bool> &irredundant) {
    const std::vector<bool> aligned = aux_aligned(H.Ae, dot, i);
    if (std::count(aligned.begin(), aligned.end(), true) <= 1) {
        return false;
    }
    for (std::size_t j = 0; j < H.Ae.size(); ++j) {
        if (aligned[j] && !aux_same(H.be[j], H.be[i])) {
            return true;
        }
    }
    for (std::size_t j = 0; j < H.Ae.size(); ++j) {
        if (aligned[j]) {
            irredundant[j] = false;
        }
    }
    irredundant[i] = true;
    return false;
}


// One dimension -----------------------------------------------------------------------------------

/// Reduces the equalities of a one-dimensional set: normalized to a x = 1 or a x = 0, they must
/// all be the same equation; then only the first stays, as x = be / a. True if they disagree.
bool aux_reduce_equalities_1d(HostH &H, double tol) {
    priv_normalize_offsets(H);
    if (H.Ae.size() <= 1) {
        return false;
    }
    std::vector<double> ones, zeros;
    bool near_one = false, near_zero = false;
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        near_one = near_one || within_tol(H.be[i], 1.0, tol);
        near_zero = near_zero || within_tol(H.be[i], 0.0, tol);
        if (aux_same(H.be[i], 1.0)) {
            ones.push_back(H.Ae[i][0]);
        }
        if (aux_same(H.be[i], 0.0)) {
            zeros.push_back(H.Ae[i][0]);
        }
    }
    // x = 0 and x = c cannot both hold
    const auto disagree = [&](const std::vector<double> &a) {
        return a.size() > 1 &&
               !std::all_of(a.begin(), a.end(), [&](double x) { return within_tol(x, a[0], tol); });
    };
    if ((near_one && near_zero) || disagree(ones) || disagree(zeros)) {
        return true;
    }
    // all equalities are the first: keep it as x = be / a
    const double a = H.Ae[0][0], offset = H.be[0] / a;
    H.Ae = {{1.0}};
    H.be = {offset};
    return false;
}

/// The offsets be / |a| of the equalities, as the normalization of the equalities gives them.
Row aux_equality_offsets(const HostH &H) {
    Row offsets = H.be;
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        offsets[i] = H.be[i] / std::abs(H.Ae[i][0]);
    }
    return offsets;
}

/// The rows x <= upper and -x <= lower of the unit rows with the smallest offsets, if there are
/// any.
struct UnitBounds {
    bool has_upper = false, has_lower = false;
    double upper = HUGE_VAL, lower = HUGE_VAL;
};

UnitBounds aux_unit_bounds(const HostH &H) {
    HostH normalized = H;
    priv_normalize_rows(normalized);
    UnitBounds out;
    for (std::size_t i = 0; i < normalized.A.size(); ++i) {
        if (normalized.A[i][0] > 0.0) {
            out.has_upper = true;
            out.upper = std::min(out.upper, normalized.b[i]);
        } else {
            out.has_lower = true;
            out.lower = std::min(out.lower, normalized.b[i]);
        }
    }
    return out;
}

/// Sets the rows to the bounds and checks the equality against them; true if the set is empty (H is
/// then cleared).
bool aux_apply_bounds_1d(HostH &H, const UnitBounds &bounds, const Row &offsets, double tol) {
    // only one side is bounded: that row alone
    if (bounds.has_upper != bounds.has_lower) {
        H.A = {{bounds.has_upper ? 1.0 : -1.0}};
        H.b = {bounds.has_upper ? bounds.upper : bounds.lower};
        return false;
    }
    // x <= upper and -x <= lower: x >= -lower
    if (bounds.upper < -bounds.lower && !within_tol(bounds.upper, -bounds.lower, tol)) {
        priv_clear(H);
        return true;
    }
    H.A = {{1.0}, {-1.0}};
    H.b = {bounds.upper, bounds.lower};
    if (!H.Ae.empty()) {
        for (const double value : offsets) {
            if (value > bounds.upper || value < -bounds.lower) {
                priv_clear(H);
                return true;
            }
        }
        // the equality alone satisfies the rows
        H.A.clear();
        H.b.clear();
    }
    return false;
}


// Two dimensions (continued) ----------------------------------------------------------------------

/// Two or fewer rows are left: one row is minimal, two are checked by aux_two_halfspaces; true if
/// the set is empty (H is then cleared).
bool aux_compact_few_2d(HostH &H, double tol) {
    if (H.A.size() == 1) {
        return false;
    }
    const bool empty = aux_two_halfspaces(H, tol);
    if (empty) {
        priv_clear(H);
    }
    return empty;
}

/// Drops the rows that the two rows around them make redundant, walking around the polygon:
/// the rows are ordered by angle (degrees in `angles`), at least three.
void aux_remove_redundant_2d(HostH &H, const std::vector<double> &angles) {
    const std::size_t count = H.A.size();
    // the rows turned by 90 degrees counter-clockwise
    Rows turned(count);
    for (std::size_t i = 0; i < count; ++i) {
        turned[i] = {H.A[i][1], -H.A[i][0]};
    }
    std::vector<bool> kept(count, true), unchecked(count, true);
    std::size_t start = 0, middle = 1, end = 2;
    while (std::find(unchecked.begin(), unchecked.end(), true) != unchecked.end()) {
        unchecked[middle] = false;
        // the rows around a middle one may be at most 180 degrees apart
        if (aux_angles_too_large(angles[start], angles[end])) {
            aux_increment(start, middle, end, count);
            continue;
        }
        // the point where the lines of the outer rows meet, and the middle row at that point
        const Row p1 = {H.A[start][0] * H.b[start], H.A[start][1] * H.b[start]};
        const Row p2 = {H.A[end][0] * H.b[end], H.A[end][1] * H.b[end]};
        const Row &p1vec = turned[start], p2vec = {-turned[end][0], -turned[end][1]};
        if (aux_rank_2x2(p1vec, p2vec) < 2) {
            aux_increment(start, middle, end, count);
            continue;
        }
        const Row factors = *priv_solve({{p1vec[0], p2vec[0]}, {p1vec[1], p2vec[1]}},
                                        {p2[0] - p1[0], p2[1] - p1[1]}, 0.0);
        const Row x = {p1[0] + factors[0] * turned[start][0],
                       p1[1] + factors[0] * turned[start][1]};
        const double value = priv_dot(H.A[middle], x);
        if (H.b[middle] > value || within_tol(H.b[middle], value, numerics::kPolytopeMiddle)) {
            // the middle row is redundant
            kept[middle] = false;
            middle = end;
            end = end + 1 < count ? end + 1 : 0;
        } else {
            aux_increment(start, middle, end, count);
        }
    }
    H.A = priv_select(H.A, kept);
    H.b = priv_select(H.b, kept);
}

/// The rows by angle (degrees, returned) without the parallel ones.
std::vector<double> aux_by_angle(HostH &H) {
    std::vector<double> angles = aux_sort_by_angle(H);
    aux_remove_parallel(H, angles);
    return angles;
}


// Several dimensions (continued) ------------------------------------------------------------------

/// Whether every flag is set.
bool aux_all(const std::vector<bool> &flags) {
    return std::all_of(flags.begin(), flags.end(), [](bool x) { return x; });
}

/// Drops the redundant rows of a nonempty set: a row is redundant if the set without it stays
/// below its offset along it; `irredundant` marks the rows that are not checked. True if a program
/// is infeasible (the set is empty, H is then cleared).
bool aux_drop_redundant(HostH &H, std::vector<bool> &irredundant, double tol) {
    const std::size_t count = H.A.size();
    std::vector<bool> keep(count, true);
    for (std::size_t i = 0; i < count; ++i) {
        if (irredundant[i]) {
            continue;
        }
        keep[i] = false;
        HostH rest = H;
        rest.A = priv_select(H.A, keep);
        rest.b = priv_select(H.b, keep);
        const Support s = priv_support(rest, H.A[i], true);
        keep[i] = true;
        if (s.status == Support::Status::infeasible) {
            priv_clear(H);
            return true;
        }
        if (s.status == Support::Status::optimal &&
            (s.value < H.b[i] || within_tol(s.value, H.b[i], tol))) {
            keep[i] = false;
            // the rows active at the optimal point are needed
            for (std::size_t j = 0; j < count; ++j) {
                if (within_tol(priv_dot(H.A[j], s.x), H.b[j], tol)) {
                    irredundant[j] = true;
                }
            }
        }
    }
    H.A = priv_select(H.A, keep);
    H.b = priv_select(H.b, keep);
    return false;
}


// The rows left out -------------------------------------------------------------------------------

/// Whether the row a'x <= b is one of the inequalities of H, unchanged.
bool aux_has_row(const HostH &H, const Row &a, double b) {
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (H.b[i] == b && H.A[i] == a) {
            return true;
        }
    }
    return false;
}

/// Brings back the inequalities of `before` that H leaves out and that are not proved to follow
/// from the rows and equalities of H (priv_row_follows).
void aux_restore_unproved(const HostH &before, HostH &H) {
    // the angle order, the alignment and the programs with their tolerances only propose H's rows
    HostH restored = H;
    for (std::size_t i = 0; i < before.A.size(); ++i) {
        if (!aux_has_row(H, before.A[i], before.b[i]) &&
            !priv_row_follows(H, before.A[i], before.b[i])) {
            restored.A.push_back(before.A[i]);
            restored.b.push_back(before.b[i]);
        }
    }
    H = std::move(restored);
}

/// Gives one row per group of aligned inequalities and drops the redundant ones; true if empty.
bool aux_compact_inequalities(HostH &H, double tol) {
    const HostH before = H;
    priv_compact_aligned_inequalities(H, tol);
    // the rest depends on the dimension
    const bool empty = H.n == 1   ? priv_compact_1d(H, tol)
                       : H.n == 2 ? priv_compact_2d(H, tol)
                                  : priv_compact_nd(H, tol);
    // of two dimensions or more, a row is left out only if it is proved to follow from the others
    if (!empty && H.n > 1) {
        aux_restore_unproved(before, H);
    }
    return empty;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Normalization -----------------------------------------------------------------------------------

void priv_normalize_offsets(HostH &H) {
    // 1. an inequality's offset becomes +1 or -1 (zero stays), its row scaled alike
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        if (H.b[i] != 0.0) {
            const double scale = std::abs(H.b[i]);
            aux_divide(H.A[i], scale);
            H.b[i] = H.b[i] > 0.0 ? 1.0 : -1.0;
        }
    }
    // 2. an equality's offset becomes 1 (zero stays), its row scaled alike
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (H.be[i] != 0.0) {
            aux_divide(H.Ae[i], H.be[i]);
            H.be[i] = 1.0;
        }
    }
}

void priv_normalize_rows(HostH &H) {
    // 1. every inequality row of nonzero length gets length 1, its offset scaled alike
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        const double norm = priv_norm(H.A[i]);
        if (!aux_zero(norm)) {
            aux_divide(H.A[i], norm);
            H.b[i] /= norm;
        }
    }
    // 2. the equalities too
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        const double norm = priv_norm(H.Ae[i]);
        if (!aux_zero(norm)) {
            aux_divide(H.Ae[i], norm);
            H.be[i] /= norm;
        }
    }
}


// The proof of a row left out ---------------------------------------------------------------------

bool priv_row_follows(const HostH &H, const Row &a, double b) {
    // 1. the proved maximum of a'x over H
    const Support s = priv_support(H, a, true);
    // 2. it is at most b, or H has no point
    return s.status == Support::Status::infeasible ||
           (s.status == Support::Status::optimal && s.value <= b);
}


// Rows that say nothing, rows that repeat ---------------------------------------------------------


// Rows that repeat --------------------------------------------------------------------------------

void priv_snap_opposite_rows(HostH &H, double tol) {
    // 1. every later row that is the negative of an earlier one up to tol becomes exactly that
    std::vector<bool> snapped(H.A.size(), false);
    // 2. each row against the later ones, itself not snapped before
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        for (std::size_t j = i + 1; !snapped[i] && j < H.A.size(); ++j) {
            bool opposite = within_tol(H.b[j] + H.b[i], 0.0, tol);
            for (std::size_t k = 0; opposite && k < H.A[i].size(); ++k) {
                opposite = within_tol(H.A[j][k] + H.A[i][k], 0.0, tol);
            }
            if (opposite) {
                H.A[j] = aux_negated(H.A[i]);
                H.b[j] = -H.b[i];
                snapped[j] = true;
            }
        }
    }
}

void priv_compact_aligned_inequalities(HostH &H, double tol) {
    // 1. the rows sorted: ascending by the first column, then the second, and so on
    const SortedRows sorted = aux_sort_rows(H);
    // 2. runs of equal rows give one row with the smallest offset
    SortedRows merged = aux_merge_runs(sorted, tol);
    // 3. the rows and offsets that are left
    H.A = std::move(merged.A);
    H.b = std::move(merged.b);
}

bool priv_compact_aligned_equalities(HostH &H) {
    // 1. the products of all pairs of equalities
    const Rows dot = aux_gram(H.Ae);
    // 2. the equalities that no earlier one is aligned with
    std::vector<bool> irredundant(H.Ae.size(), true);
    // 3. aligned equalities must agree in the offset, else no point satisfies both
    for (std::size_t i = 0; i < H.Ae.size(); ++i) {
        if (irredundant[i] && aux_merge_aligned(H, dot, i, irredundant)) {
            priv_clear(H);
            return true;
        }
    }
    // 4. the irredundant equalities with their offsets
    H.Ae = priv_select(H.Ae, irredundant);
    H.be = priv_select(H.be, irredundant);
    // 5. the set is not empty
    return false;
}


// One dimension -----------------------------------------------------------------------------------

bool priv_compact_1d(HostH &H, double tol) {
    // 1. equalities become a x = 1 or a x = 0, and must all be one equation, else the set is empty
    if (!H.Ae.empty() && aux_reduce_equalities_1d(H, tol)) {
        priv_clear(H);
        return true;
    }
    // 2. without inequalities nothing more is to be done
    if (H.A.empty()) {
        return false;
    }
    // 3. the offsets of the equalities as the normalization gives them
    const Row offsets = aux_equality_offsets(H);
    // 4. the unit rows x <= b and -x <= b with the smallest offsets
    const UnitBounds bounds = aux_unit_bounds(H);
    // 5. the rows of the bounds, checked against the equality; empty if they contradict each other
    return aux_apply_bounds_1d(H, bounds, offsets, tol);
}


// Two dimensions ----------------------------------------------------------------------------------

bool priv_compact_2d(HostH &H, double tol) {
    // 1. aligned equalities must agree, else the set is empty
    if (!H.Ae.empty() && priv_compact_aligned_equalities(H)) {
        priv_clear(H);
        return true;
    }
    // 2. without inequalities nothing more is to be done
    if (H.A.empty()) {
        return false;
    }
    // 3. the rows ordered by angle (degrees), the parallel ones removed
    const std::vector<double> angles = aux_by_angle(H);
    // 4. one or two rows are checked on their own
    if (H.A.size() <= 2) {
        return aux_compact_few_2d(H, tol);
    }
    // 5. the rows that the rows around them make redundant go
    aux_remove_redundant_2d(H, angles);
    // 6. the set is not empty
    return false;
}


// Several dimensions ------------------------------------------------------------------------------

bool priv_compact_nd(HostH &H, double tol) {
    // 1. without rows nothing is to be done
    if (H.b.empty()) {
        return false;
    }
    // 2. rows orthogonal to all others are irredundant; aligned rows with larger offsets go
    std::vector<bool> irredundant = aux_irredundant(H);
    // 3. all rows irredundant: done
    if (aux_all(irredundant)) {
        return false;
    }
    // 4. an empty set has no rows
    if (priv_is_empty(H)) {
        priv_clear(H);
        return true;
    }
    // 5. a row is redundant if the set without it stays below its offset along it
    return aux_drop_redundant(H, irredundant, tol);
}

bool priv_compact_all(HostH &H, double tol, bool &minimal) {
    // 1. not minimal until the rows are compacted
    minimal = false;
    // 2. rows 0 <= b go, a row 0 <= b with b < 0 means empty
    if (priv_compact_zeros(H, tol)) {
        return true;
    }
    // 3. inequalities that are exactly the negative of each other become equalities
    priv_compact_to_equality(H);
    // 4. equalities can only be redundant if they are aligned
    if (priv_compact_aligned_equalities(H)) {
        return true;
    }
    // 5. aligned inequalities give one row, redundant ones go
    const bool empty = aux_compact_inequalities(H, tol);
    // 6. now the rows are minimal
    minimal = true;
    return empty;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
