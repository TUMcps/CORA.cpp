// priv_compass_search - see priv_compass_search.h
//
// Every coordinate is tried up and down; the first move that lowers the cost is taken. A round
// without a move halves the step.
//
// Syntax:
//           int evaluations = priv_compass_search(x, lower, upper, step, least_step, n, improves);
//
// See also: priv_compass_search.h

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the search of the grey-box syntheses, where CORA calls fmincon.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/linear_sys_dt/private/priv_compass_search.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace cora::dynamics {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The search of priv_compass_search.
int aux_search(std::vector<double> x, const std::vector<double> &lower,
               const std::vector<double> &upper, double step, double least_step,
               int max_evaluations,
               const std::function<bool(const std::vector<double> &)> &improves) {
    // 1. the start
    improves(x);
    int evaluations = 1;
    // 2. the moves, until the step is small or the calls are used up
    while (step > least_step && evaluations < max_evaluations) {
        bool moved = false;
        for (std::size_t i = 0; i < x.size() && !moved; ++i) {
            for (const double s : {step, -step}) {
                std::vector<double> y = x;
                y[i] = std::min(upper[i], std::max(lower[i], y[i] + s));
                if (y[i] != x[i] && evaluations < max_evaluations) {
                    ++evaluations;
                    if (improves(y)) {
                        x = std::move(y);
                        moved = true;
                        break;
                    }
                }
            }
        }
        step = moved ? step : step / 2;
    }
    return evaluations;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int priv_compass_search(std::vector<double> x, const std::vector<double> &lower,
                        const std::vector<double> &upper, double step, double least_step,
                        int max_evaluations,
                        const std::function<bool(const std::vector<double> &)> &improves) {
    // 1. the moves within the box
    return aux_search(std::move(x), lower, upper, step, least_step, max_evaluations, improves);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
