// priv_verify_time - time intervals where a specification is not yet verified
//
// The methods of VerifyTime: queries on a sorted sequence of disjoint time intervals, and the
// removal of a verified interval.
//
// Syntax:
//           VerifyTime T({{0, 2}});
//           T.setdiff(0.5, 1);
//           bool hit = T.is_intersecting(0, 0.1);
//
// Inputs:
//           bounds - the pairs, in order
//
// Outputs:
//           hit - whether a time interval intersects the intervals
//
// See also: priv_reach_adaptive, priv_verify_ra_zonotope
//
// References:
//    [1] M. Wetzlinger et al. "Fully automated verification of linear systems using inner- and
//        outer-approximations of reachable sets", IEEE TAC, 2023.

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Mark Wetzlinger
// CORA: global/classes/verifyTime.m
// CORA.cpp: coracpp/global/verify_time

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "global/exact_time.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Bounds = VerifyTime::Bounds;

/// Appends what remains of the interval iv after [t0, t1] is removed: the parts before t0 and
/// after t1.
void aux_remove(const std::array<double, 2> &iv, double t0, double t1, Bounds &kept) {
    if (t1 <= iv[0] || t0 >= iv[1]) {
        kept.push_back(iv);
        return;
    }
    if (iv[0] < t0) {
        kept.push_back({iv[0], t0});
    }
    if (t1 < iv[1]) {
        kept.push_back({t1, iv[1]});
    }
}

/// The intervals without the remainders shorter than kTimeRound, which are rounding errors of the
/// times.
void aux_drop_short(Bounds &kept) {
    kept.erase(std::remove_if(kept.begin(), kept.end(),
                              [](const std::array<double, 2> &iv) {
                                  return std::abs(iv[1] - iv[0]) < numerics::kTimeRound;
                              }),
               kept.end());
}

/// The intervals of all times, sorted.
Bounds aux_sorted(const std::vector<VerifyTime> &times) {
    Bounds all;
    for (const VerifyTime &t : times) {
        all.insert(all.end(), t.bounds.begin(), t.bounds.end());
    }
    std::sort(all.begin(), all.end());
    return all;
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The time intervals ------------------------------------------------------------------------------

VerifyTime VerifyTime::compact() const {
    // 1. at most one interval is compact already
    if (bounds.size() <= 1) {
        return *this;
    }
    // 2. intervals that touch up to this tolerance merge
    const double tol = machine_eps() * (final_time() - start_time());
    // 3. the compact intervals start with the first one
    VerifyTime out;
    out.bounds.push_back(bounds[0]);
    // 4. an interval starting where the previous one ends extends it
    for (std::size_t i = 1; i < bounds.size(); ++i) {
        if (within_tol(out.bounds.back()[1], bounds[i][0], tol)) {
            out.bounds.back()[1] = bounds[i][1];
        } else {
            out.bounds.push_back(bounds[i]);
        }
    }
    // 5. the compact intervals
    return out;
}

bool VerifyTime::contains(double t) const {
    // 1. t lies in one of the intervals
    for (const auto &b : bounds) {
        if (b[0] <= t && b[1] >= t) {
            return true;
        }
    }
    // 2. in none
    return false;
}

bool VerifyTime::is_intersecting(double t0, double t1) const {
    // 1. no intervals, no intersection
    if (bounds.empty()) {
        return false;
    }
    // 2. nothing outside of the first and the last time
    if (t1 <= start_time() || t0 > final_time()) {
        return false;
    }
    // 3. a gap between two intervals that covers [t0, t1] leaves nothing to intersect
    for (std::size_t i = 0; i + 1 < bounds.size(); ++i) {
        if (t0 >= bounds[i][1] && t1 <= bounds[i + 1][0]) {
            return false;
        }
    }
    // 4. otherwise [t0, t1] hits an interval
    return true;
}

bool VerifyTime::time_until_switch(double t, double &t_switch, bool &inside) const {
    // 1. no intervals, no switch
    if (bounds.empty()) {
        return false;
    }
    // 2. the compact intervals
    const VerifyTime c = compact();
    // 3. the flattened bounds lower_1, upper_1, lower_2, ...: the first one after t is the switch
    for (std::size_t i = 0; i < 2 * c.bounds.size(); ++i) {
        const double v = c.bounds[i / 2][i % 2];
        if (t < v && !within_tol(t, v)) {
            t_switch = v - t;
            inside = (i + 1) % 2 == 0;
            return true;
        }
    }
    // 4. no switch after t
    return false;
}

void VerifyTime::setdiff(double t0, double t1) {
    // 1. the remainders
    Bounds kept;
    // 2. what remains of every interval
    for (const auto &iv : bounds) {
        aux_remove(iv, t0, t1, kept);
    }
    // 3. remainders shorter than kTimeRound are rounding errors of the times
    aux_drop_short(kept);
    // 4. the remainders are the intervals
    bounds = std::move(kept);
}

VerifyTime VerifyTime::unify(const std::vector<VerifyTime> &times) {
    // 1. the intervals of all times, sorted
    const Bounds all = aux_sorted(times);
    // 2. the union starts empty
    VerifyTime out;
    // 3. overlapping or touching intervals merge into one
    for (const auto &iv : all) {
        if (!out.bounds.empty() && iv[0] <= out.bounds.back()[1]) {
            out.bounds.back()[1] = std::max(out.bounds.back()[1], iv[1]);
        } else {
            out.bounds.push_back(iv);
        }
    }
    // 4. the union
    return out;
}


// The exact intervals -----------------------------------------------------------------------------

void priv_verify_setdiff_exact(ExactIntervals &U, const ExactTime &t0, const ExactTime &t1) {
    // 1. what remains of the intervals
    ExactIntervals kept;
    // 2. an interval outside of [t0, t1] stays, any other keeps the parts before t0 and after t1
    for (const auto &iv : U) {
        if (t1 <= iv[0] || iv[1] <= t0) {
            kept.push_back(iv);
            continue;
        }
        if (iv[0] < t0) {
            kept.push_back({iv[0], t0});
        }
        if (t1 < iv[1]) {
            kept.push_back({t1, iv[1]});
        }
    }
    // 3. the remainders are the intervals
    U = std::move(kept);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
