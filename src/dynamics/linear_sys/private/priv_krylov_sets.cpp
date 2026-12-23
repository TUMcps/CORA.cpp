// priv_krylov_sets - the sets of a step of the sound Krylov reach from the steps of its vectors
//
// LinearSys.step_krylovSets: the homogeneous set at each end of the step is Zonotope.ofEntryBounds
// of the boxes of the center and the generators. The input's integrand is boxed per column of B by
// its terms times [c_u - rho_u, c_u + rho_u]; the input's solution at a time of the step is the
// sums so far plus the step up to it. The set at the end is the end plus one box of the input and
// the errors, the set over the step the linComb of both ends (pairSum, pairDiff, half(c1 - c2))
// plus one box of the curvature too; both reduced by Girard's rule (Zonotope.reduceGirard: a stable
// merge sort, largest metric first). A diagonal generator has the metric |x| - |x| and adds only to
// its row.
//
// Syntax:
//           KrylovSets sets(o, c_u, rho_u, dt, order, like);
//           auto [time_point, time_interval] = sets.next(center, generators, columns);
//
// Inputs:
//           o - the number of outputs
//           c_u - the center of the input set
//           rho_u - the sums of the magnitudes of the rows of the input set's generators
//           dt - the step size
//           order - the zonotope order of the reduction
//           like - a tensor with the backend, device and dtype of the sets
//           center - the step of the center of R0 (KrylovTrack)
//           generators - the steps of the generators of R0
//           columns - the steps of the columns of B
//
// Outputs:
//           time_point - the output set at the end of the step
//           time_interval - the output set over the step
//
// See also: priv_krylov_reach.h, priv_krylov_track.cpp
//
// References:
//    [1] M. Althoff. "Reachability analysis of large linear systems with uncertain inputs in the
//        Krylov subspace", IEEE TAC 65(2), 2020, pp. 477-492.

// Authors:       Claude Opus 5.5
// Written:       21-December-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSys/private/priv_krylov_R_uTrans.m
// CORA: contDynamics/@linearSys/private/priv_inputSolution_Krylov.m
// CORALean: ContDynamics/LinearSys/Operations/ReachKrylovSoundFloat.lean
// CORALean: ContSet/Zonotope/Float/Operations/ReduceGirard.lean
// CORALean: ContSet/Zonotope/Float/Operations/LinComb.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_krylov_reach.h"
#include "dynamics/linear_sys/private/priv_krylov_rounding.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;
using Steps = std::vector<const KrylovTrackStep *>;

/// A generator: a dense vector of the outputs (at < 0), or the generator of a diagonal block at
/// the coordinate `at` (its other entries +0).
struct Column {
    const double *v;
    int64_t at;
};


// The reduction -----------------------------------------------------------------------------------

/// Zonotope.girardMetric: sumUp |g| - maximumOver |g|. Of a diagonal generator x e_j this is
/// |x| - |x|: the other entries are |+0| = -0, which change neither the sum from +0 nor the
/// maximum.
double aux_metric(const Column &g, int64_t o) {
    if (g.at >= 0) {
        const double a = lean_absolute(g.v[g.at]);
        return a - a;
    }
    const auto f = [&](int64_t i) { return lean_absolute(g.v[i]); };
    return lean_sum(o, f) - lean_max_over(o, f);
}

/// List.mergeSort of xs[first, last) by `le a b = metric b <= metric a` (the larger first, stable):
/// the first (n + 1) / 2 and the rest sorted, then merged, the left one first where le holds;
/// `half` holds the left half while merging, one buffer for all levels.
void aux_merge_sort(std::vector<int64_t> &xs, size_t first, size_t last, const Vec &metric,
                    std::vector<int64_t> &half) {
    if (last - first < 2) {
        return;
    }
    const size_t middle = first + (last - first + 1) / 2;
    aux_merge_sort(xs, first, middle, metric, half);
    aux_merge_sort(xs, middle, last, metric, half);
    half.assign(xs.begin() + std::ptrdiff_t(first), xs.begin() + std::ptrdiff_t(middle));
    size_t i = 0, j = middle, at = first;
    while (i < half.size() && j < last) {
        const bool le = metric[size_t(xs[j])] <= metric[size_t(half[i])];
        xs[at++] = le ? half[i++] : xs[j++];
    }
    // a rest of the right half is in place already
    while (i < half.size()) {
        xs[at++] = half[i++];
    }
}

/// The box of Girard's rule: per row the magnitudes of the generators sorted[keep..], summed from
/// the last (the -0 of a diagonal generator's other rows changes no sum from +0).
Vec aux_girard_box(const std::vector<Column> &gens, const std::vector<int64_t> &sorted, size_t keep,
                   int64_t o) {
    Vec box(static_cast<size_t>(o), 0.0);
    for (size_t l = gens.size(); l-- > keep;) {
        const Column &g = gens[size_t(sorted[l])];
        if (g.at >= 0) {
            box[size_t(g.at)] = lean_absolute(g.v[g.at]) + box[size_t(g.at)];
            continue;
        }
        for (int64_t i = 0; i < o; ++i) {
            box[size_t(i)] = lean_absolute(g.v[i]) + box[size_t(i)];
        }
    }
    return box;
}

/// The generators kept as rows and the diagonal of the box below them, into `rows`; +0 at their
/// places with `clear`.
void aux_write_rows(const std::vector<Column> &gens, const std::vector<int64_t> &kept,
                    const Vec &box, bool clear, Vec &rows) {
    if (rows.empty()) {
        return;
    }
    const size_t o = rows.size() / (kept.size() + box.size());
    for (size_t l = 0; l < kept.size(); ++l) {
        const Column &g = gens[size_t(kept[l])];
        const size_t first = g.at >= 0 ? size_t(g.at) : 0, last = g.at >= 0 ? first + 1 : o;
        for (size_t i = first; i < last; ++i) {
            rows[l * o + i] = clear ? 0.0 : g.v[i];
        }
    }
    for (size_t i = 0; i < box.size(); ++i) {
        rows[(kept.size() + i) * o + i] = clear ? 0.0 : box[i];
    }
}

/// The zonotope of c and the generators, by Zonotope.reduceGirard: above order o generators the
/// (order - 1) o of the largest metric stay, in the order of the sort, the rest becomes the box.
/// `rows` holds them on the way to the tensor, +0 before and after.
Zonotope aux_zonotope(const Vec &c, const std::vector<Column> &gens, int order, int64_t o,
                      const Tensor &like, Vec &rows) {
    std::vector<int64_t> kept(gens.size());
    for (size_t j = 0; j < gens.size(); ++j) {
        kept[j] = int64_t(j);
    }
    // the kept ones in the order of the sort, and the box of the rest
    Vec box;
    if (int64_t(order) * o < int64_t(gens.size())) {
        Vec metric(gens.size());
        for (size_t j = 0; j < gens.size(); ++j) {
            metric[j] = aux_metric(gens[j], o);
        }
        std::vector<int64_t> half;
        aux_merge_sort(kept, 0, kept.size(), metric, half);
        const auto keep = size_t(int64_t(order - 1) * o);
        box = aux_girard_box(gens, kept, keep, o);
        kept.resize(keep);
    }
    // the generators as rows: the kept ones, then the diagonal box
    const auto m = int64_t(kept.size()) + (box.empty() ? 0 : o);
    rows.resize(size_t(m * o), 0.0);
    aux_write_rows(gens, kept, box, false, rows);
    Zonotope out(Tensor::like(like, c, {o}), Tensor::like(like, rows, {m, o}));
    aux_write_rows(gens, kept, box, true, rows);
    return out;
}


// The ends and the boxes --------------------------------------------------------------------------

/// The homogeneous set at one end of the step (LinearSys.step_krylovEnd): the lower ends of the
/// boxes of the center and the generators, which at nearest are points.
struct End {
    const Vec &c;
    std::vector<const Vec *> G;
};
End aux_end(const KrylovTrackStep &rc, const Steps &rg, bool stop) {
    End out{stop ? rc.stop_lo : rc.start_lo, {}};
    for (const KrylovTrackStep *g : rg) {
        out.G.push_back(stop ? &g->stop_lo : &g->start_lo);
    }
    return out;
}

/// LinearSys.step_krylovErrSum in output r: the radius of the center plus those of the generators.
double aux_error_sum(const KrylovTrackStep &rc, const Steps &rg, Vec KrylovTrackStep::*error,
                     size_t r) {
    return (rc.*error)[r] +
           lean_sum(int64_t(rg.size()), [&](int64_t i) { return (rg[size_t(i)]->*error)[r]; });
}

/// The magnitude of entry r of a box.
double aux_magnitude(const Vec &lo, const Vec &hi, size_t r) {
    return lean_maximum(lean_absolute(lo[r]), lean_absolute(hi[r]));
}

/// LinearSys.step_krylovTerm of column R in output r: both ends with their errors, the
/// curvature and the window's error.
void aux_term(const KrylovTrackStep &R, size_t r, double &lo, double &hi) {
    lo = (lean_minimum(R.start_lo[r] - R.start_err[r], R.stop_lo[r] - R.stop_err[r]) +
          R.curv_lo[r]) -
         R.err[r];
    hi = (lean_maximum(R.start_hi[r] + R.start_err[r], R.stop_hi[r] + R.stop_err[r]) +
          R.curv_hi[r]) +
         R.err[r];
}

/// The input's integrand J over the step: per output the terms of the columns times
/// [c_u - rho_u, c_u + rho_u], from below and above.
std::pair<Vec, Vec> aux_integrand(const Steps &rb, const Vec &c_u, const Vec &rho_u, size_t o) {
    Vec lo(o), hi(o);
    const auto m = int64_t(rb.size());
    for (size_t r = 0; r < o; ++r) {
        lo[r] = lean_sum(m, [&](int64_t l) {
            double a = 0, b = 0;
            aux_term(*rb[size_t(l)], r, a, b);
            const double mag = lean_maximum(lean_absolute(a), lean_absolute(b));
            return lean_mul_lo(a, b, c_u[size_t(l)], c_u[size_t(l)]) - mag * rho_u[size_t(l)];
        });
        hi[r] = lean_sum(m, [&](int64_t l) {
            double a = 0, b = 0;
            aux_term(*rb[size_t(l)], r, a, b);
            const double mag = lean_maximum(lean_absolute(a), lean_absolute(b));
            return lean_mul_hi(a, b, c_u[size_t(l)], c_u[size_t(l)]) + mag * rho_u[size_t(l)];
        });
    }
    return {std::move(lo), std::move(hi)};
}

/// Interval.zonotope of a box per output: its center and its radius about it.
struct Box {
    Vec c, radius;
};

/// The one box of each set as Interval.zonotope's centers and radii: tp, the input's solution at a
/// time of the step plus the errors of the windows and of the iterates at the end, and ti, the same
/// with the iterates' errors at the worse end plus the curvature (a generator's by [-1, 1]).
std::pair<Box, Box> aux_boxes(const std::pair<Vec, Vec> &J, const Vec &I_lo, const Vec &I_hi,
                              double dt, const KrylovTrackStep &rc, const Steps &rg) {
    const size_t o = I_lo.size();
    std::pair<Box, Box> out{{Vec(o), Vec(o)}, {Vec(o), Vec(o)}};
    const auto box = [](double lo, double hi, Box &b, size_t r) {
        b.c[r] = lean_half_rounded(lo + hi);
        b.radius[r] = lean_maximum(hi - b.c[r], b.c[r] - lo);
    };
    for (size_t r = 0; r < o; ++r) {
        const double U_lo = I_lo[r] + dt * lean_minimum(J.first[r], 0.0);
        const double U_hi = I_hi[r] + dt * lean_maximum(J.second[r], 0.0);
        // the errors of the windows, and of the iterates at the start and at the end
        const double kappa = aux_error_sum(rc, rg, &KrylovTrackStep::err, r);
        const double rho_s = aux_error_sum(rc, rg, &KrylovTrackStep::start_err, r);
        const double rho_e = aux_error_sum(rc, rg, &KrylovTrackStep::stop_err, r);
        const double at_end = kappa + rho_e, over = kappa + lean_maximum(rho_s, rho_e);
        // the generators' curvatures
        const double km = lean_sum(int64_t(rg.size()), [&](int64_t i) {
            return aux_magnitude(rg[size_t(i)]->curv_lo, rg[size_t(i)]->curv_hi, r);
        });
        box(U_lo - at_end, U_hi + at_end, out.first, r);
        box((U_lo - over) + (rc.curv_lo[r] - km), (U_hi + over) + (rc.curv_hi[r] + km), out.second,
            r);
    }
    return out;
}


// The sets ----------------------------------------------------------------------------------------

/// The set at the end: the end Ze plus Interval.zonotope of tp, reduced.
Zonotope aux_time_point(const End &Ze, const Box &tp, int order, const Tensor &like, Vec &rows) {
    const size_t o = Ze.c.size();
    Vec c(o);
    for (size_t r = 0; r < o; ++r) {
        c[r] = Ze.c[r] + tp.c[r];
    }
    std::vector<Column> gens;
    gens.reserve(Ze.G.size() + o);
    for (const Vec *g : Ze.G) {
        gens.push_back({g->data(), -1});
    }
    for (size_t j = 0; j < o; ++j) {
        gens.push_back({tp.radius.data(), int64_t(j)});
    }
    return aux_zonotope(c, gens, order, int64_t(o), like, rows);
}

/// The generators of Zs.linComb(Ze) plus the box ti: pairSum, pairDiff, half(c_s - c_e), the box;
/// the vectors they point to are stored in `store`.
std::vector<Column> aux_lin_comb(const End &Zs, const End &Ze, const Box &ti,
                                 std::vector<Vec> &store) {
    const size_t o = Zs.c.size(), h = Zs.G.size();
    store.assign(2 * h + 1, Vec(o));
    for (size_t r = 0; r < o; ++r) {
        for (size_t i = 0; i < h; ++i) {
            store[i][r] = lean_half_rounded((*Zs.G[i])[r] + (*Ze.G[i])[r]);
            store[h + i][r] = lean_half_rounded((*Zs.G[i])[r] - (*Ze.G[i])[r]);
        }
        store[2 * h][r] = lean_half_rounded(Zs.c[r] - Ze.c[r]);
    }
    std::vector<Column> gens;
    gens.reserve(store.size() + o);
    for (const Vec &g : store) {
        gens.push_back({g.data(), -1});
    }
    for (size_t j = 0; j < o; ++j) {
        gens.push_back({ti.radius.data(), int64_t(j)});
    }
    return gens;
}

/// The set over the step: linComb of both ends plus Interval.zonotope of ti, reduced.
Zonotope aux_time_interval(const End &Zs, const End &Ze, const Box &ti, int order,
                           const Tensor &like, Vec &rows) {
    const size_t o = Zs.c.size();
    Vec c(o);
    for (size_t r = 0; r < o; ++r) {
        c[r] = lean_half_rounded(Zs.c[r] + Ze.c[r]) + ti.c[r];
    }
    std::vector<Vec> store;
    const std::vector<Column> gens = aux_lin_comb(Zs, Ze, ti, store);
    return aux_zonotope(c, gens, order, int64_t(o), like, rows);
}

} // namespace


// ===========================================  MAIN  =========================================== //

KrylovSets::KrylovSets(int64_t o, std::vector<double> c_u, std::vector<double> rho_u, double dt,
                       int order, Tensor like)
    : o_(o), c_u_(std::move(c_u)), rho_u_(std::move(rho_u)), I_lo_(size_t(o), 0.0),
      I_hi_(size_t(o), 0.0), dt_(dt), order_(order), like_(std::move(like)) {}

std::pair<Zonotope, Zonotope> KrylovSets::next(const KrylovTrackStep &rc, const Steps &rg,
                                               const Steps &rb) {
    // 1. the homogeneous sets at the start and at the end of the step
    const End Zs = aux_end(rc, rg, false);
    const End Ze = aux_end(rc, rg, true);
    // 2. the input's integrand over the step
    const std::pair<Vec, Vec> J = aux_integrand(rb, c_u_, rho_u_, size_t(o_));
    // 3. the boxes of the input's solution with the errors (tp), and with the curvature (ti)
    const auto [tp, ti] = aux_boxes(J, I_lo_, I_hi_, dt_, rc, rg);
    // 4. the sets at the end of the step and over it, reduced
    Zonotope time_point = aux_time_point(Ze, tp, order_, like_, rows_);
    Zonotope time_interval = aux_time_interval(Zs, Ze, ti, order_, like_, rows_);
    // 5. the input's sums with this step
    for (size_t r = 0; r < size_t(o_); ++r) {
        I_lo_[r] = I_lo_[r] + dt_ * J.first[r];
        I_hi_[r] = I_hi_[r] + dt_ * J.second[r];
    }
    // 6. the sets
    return {std::move(time_point), std::move(time_interval)};
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
