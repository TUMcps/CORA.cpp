// generate_random - a random formula of signal temporal logic
//
// First nr_operators random predicates over x1, ..., xn are drawn: each compares one variable x(i)
// or a random combination c' x (c uniform in [-2, 2]^n) with a random offset by <, <=, > or >=. The
// offset is uniform in [-5, 5] (one variable) or [-2, 2] (a combination), or, with a domain,
// uniform in the domain's bounds of x(i) or of c' x, so that the predicate switches inside the
// domain. Then nr_operators operators combine the list, as in CORA: a unary one (~, next, finally,
// globally) on a random entry when the list has one entry or with probability 1/2 while enough
// operators remain for the binary ones (&, |, until, release), which join two distinct random
// entries. With nested_ops, an operator that would nest more than nested_ops temporal operators is
// replaced by ~ (unary) or by & or | (binary). The times are uniform in [0, final_time], or
// multiples of time_step from time_step to final_time - time_step; a window is the hull of two
// distinct times. The result is the first entry of the list.
//
// Syntax:
//           phi = Stl::generate_random(rng);
//           phi = Stl::generate_random(rng, dimension);
//           phi = Stl::generate_random(rng, dimension, nr_operators);
//           phi = Stl::generate_random(rng, dimension, nr_operators, nested_ops);
//           phi = Stl::generate_random(rng, dimension, nr_operators, nested_ops, final_time);
//           phi = Stl::generate_random(rng, dimension, nr_operators, nested_ops, final_time,
//             time_step);
//           phi = Stl::generate_random(rng, dimension, nr_operators, nested_ops, final_time,
//             time_step, domain);
//
// Inputs:
//           rng - the random number generator; its seed makes the result repeatable
//           dimension - the number n of variables, at least 1; optional, default: that of domain,
//             else random in 1..10
//           nr_operators - the number of predicates and of operators, at least 1; optional,
//             default: random in 1..10
//           nested_ops - the most temporal operators nested in each other, non-negative;
//             optional, default: no limit
//           final_time - the largest time of a window, positive; optional, default: uniform in
//             [0, 10]
//           time_step - the step of the times, positive, with final_time >= 3 time_step;
//             optional, default: none, any time
//           domain - the interval (n) in which the predicates switch; optional, default: none
//
// Outputs:
//           phi - the random formula
//
// See also: Interval::generate_random

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"

#include "sets/cont_set/private/priv_random_dimension.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::specification {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The state of the drawing: the generator, the times (final time, step) and the nesting bound.
struct Draw {
    Rng *rng;
    double t_final;
    std::optional<double> dt;
    std::optional<int64_t> nested_ops;
    double time_next; ///< the time left for a next
};

/// A number uniform in [lo, hi].
double aux_uniform(Rng &rng, double lo, double hi) { return rng.uniform(lo, hi); }

/// An integer uniform in 1..n (MATLAB's randi(n)).
int64_t aux_randi(Rng &rng, int64_t n) { return priv_random_dimension(rng, n); }


// Predicates --------------------------------------------------------------------------------------

/// The range [a, b] of c' x over the box dom.
std::pair<double, double> aux_range(const std::vector<double> &c, const Interval &dom) {
    const std::vector<double> lo = dom.inf().data(), hi = dom.sup().data();
    double a = 0, b = 0;
    for (std::size_t j = 0; j < c.size(); ++j) {
        a += std::min(c[j] * lo[j], c[j] * hi[j]);
        b += std::max(c[j] * lo[j], c[j] * hi[j]);
    }
    return {a, b};
}

/// A random left side, one variable or a combination of all, and an offset where it switches.
std::pair<StlExpr, double> aux_side(Rng &rng, const std::vector<StlExpr> &x,
                                    const std::optional<Interval> &dom) {
    const auto n = static_cast<int64_t>(x.size());
    if (aux_uniform(rng, 0, 1) > 0.5) {
        // a single variable, the offset in its bounds
        const auto i = static_cast<std::size_t>(aux_randi(rng, n) - 1);
        const double offset = dom ? aux_uniform(rng, dom->inf().data()[i], dom->sup().data()[i])
                                  : aux_uniform(rng, -5, 5);
        return {x[i], offset};
    }
    // a combination c' x of all variables, the offset in its range over the domain
    const std::vector<double> c = rng.uniform(x.size(), -2.0, 2.0);
    StlExpr lhs = c[0] * x[0];
    for (std::size_t j = 1; j < x.size(); ++j) {
        lhs = lhs + c[j] * x[j];
    }
    const auto [a, b] = dom ? aux_range(c, *dom) : std::pair<double, double>{-2.0, 2.0};
    return {lhs, aux_uniform(rng, a, b)};
}

/// num random predicates over x: a side compared with its offset by <, <=, > or >=.
std::vector<Stl> aux_predicates(Rng &rng, const std::vector<StlExpr> &x, int64_t num,
                                const std::optional<Interval> &dom) {
    std::vector<Stl> list;
    for (int64_t i = 0; i < num; ++i) {
        const int64_t op = aux_randi(rng, 4);
        const auto [lhs, offset] = aux_side(rng, x, dom);
        list.push_back(op == 1   ? lhs < offset
                       : op == 2 ? lhs <= offset
                       : op == 3 ? lhs > offset
                                 : lhs >= offset);
    }
    return list;
}


// Times -------------------------------------------------------------------------------------------

/// The final time: given, else uniform in [0, 10]; at least three time steps.
double aux_final_time(Rng &rng, const std::optional<double> &final_time,
                      const std::optional<double> &time_step) {
    const double t = final_time ? *final_time : 10 * aux_uniform(rng, 0, 1);
    return time_step ? std::max(t, 3 * *time_step) : t;
}

/// A random time: uniform in [0, t_final], or a multiple of dt in [dt, t_final - dt].
double aux_time(Draw &d) {
    if (!d.dt) {
        return d.t_final * aux_uniform(*d.rng, 0, 1);
    }
    // at least two multiples (final_time >= 3 time_step), also where the quotient rounds down
    const auto steps =
        std::max<int64_t>(2, static_cast<int64_t>(std::floor(d.t_final / *d.dt - 1)));
    return *d.dt * static_cast<double>(aux_randi(*d.rng, steps));
}

/// A random window: the hull of two distinct random times; the time for a next shrinks by it.
StlInterval aux_window(Draw &d) {
    const double t1 = aux_time(d);
    double t2 = aux_time(d);
    while (t1 == t2) {
        t2 = aux_time(d);
    }
    d.time_next = std::max(0.0, d.time_next - std::max(t1, t2));
    return {std::min(t1, t2), std::max(t1, t2)};
}


// Operators ---------------------------------------------------------------------------------------

/// The number of temporal operators in phi below one another, the operands of until, release, &
/// and | added up (at least the depth of their nesting).
int64_t aux_nested(const Stl &phi) {
    if (!phi.temporal()) {
        return 0;
    }
    switch (phi.kind()) {
    case StlKind::finally:
    case StlKind::globally:
    case StlKind::next:
        return aux_nested(phi.lhs()) + 1;
    case StlKind::until:
    case StlKind::release:
        return aux_nested(phi.lhs()) + aux_nested(phi.rhs()) + 1;
    case StlKind::not_:
        return aux_nested(phi.lhs());
    default:
        return aux_nested(phi.lhs()) + aux_nested(phi.rhs());
    }
}

/// A unary operator on phi: next, globally, finally or ~ (only ~ beyond the nesting bound).
Stl aux_unary(Draw &d, const Stl &phi) {
    const bool temporal = !d.nested_ops || aux_nested(phi) < *d.nested_ops;
    switch (temporal ? aux_randi(*d.rng, 4) : 4) {
    case 1: {
        const double a = std::min(d.time_next, aux_time(d));
        d.time_next = std::max(0.0, d.time_next - a);
        return phi.next(a);
    }
    case 2:
        return phi.globally(aux_window(d));
    case 3:
        return phi.finally(aux_window(d));
    default:
        return ~phi;
    }
}

/// A binary operator on a and b: &, |, until or release (only & or | beyond the nesting bound).
Stl aux_binary(Draw &d, const Stl &a, const Stl &b) {
    const bool temporal = !d.nested_ops || aux_nested(a) + aux_nested(b) < *d.nested_ops;
    const int64_t op = aux_randi(*d.rng, temporal ? 4 : 2);
    if (op <= 2) {
        return op == 1 ? a & b : a | b;
    }
    const StlInterval w = aux_window(d);
    return op == 3 ? a.until(b, w) : a.release(b, w);
}

/// num_ops operators on the list: unary on a random entry when the list has one entry or, with
/// probability 1/2, while enough remain for the binary ones, which join two distinct entries.
Stl aux_combine(Draw &d, std::vector<Stl> list, int64_t num_ops) {
    const auto num_bin = static_cast<int64_t>(std::ceil(std::log2(static_cast<double>(num_ops))));
    int64_t num_un = 0;
    for (int64_t i = 0; i < num_ops; ++i) {
        const auto len = static_cast<int64_t>(list.size());
        if (len == 1 || (aux_uniform(*d.rng, 0, 1) > 0.5 && num_un < num_ops - num_bin)) {
            const auto k = static_cast<std::size_t>(aux_randi(*d.rng, len) - 1);
            list[k] = aux_unary(d, list[k]);
            ++num_un;
            continue;
        }
        // two distinct entries, the second one removed
        const auto k1 = static_cast<std::size_t>(aux_randi(*d.rng, len) - 1);
        auto k2 = static_cast<std::size_t>(aux_randi(*d.rng, len - 1) - 1);
        k2 += k2 >= k1 ? 1 : 0;
        list[k1] = aux_binary(d, list[k1], list[k2]);
        list.erase(list.begin() + static_cast<std::ptrdiff_t>(k2));
    }
    return list.front();
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if an option is out of its range or the domain does not fit the dimension.
void aux_check_inputs(const std::optional<int64_t> &dimension,
                      const std::optional<int64_t> &nr_operators,
                      const std::optional<int64_t> &nested_ops,
                      const std::optional<double> &final_time,
                      const std::optional<double> &time_step,
                      const std::optional<Interval> &domain) {
    if (!((!dimension || *dimension >= 1) && (!nr_operators || *nr_operators >= 1) &&
          (!nested_ops || *nested_ops >= 0))) {
        CORA_FAIL(Error::wrong_value, std::string("the dimension and the number of operators must "
                                                  "be at least 1, the nesting at least 0"));
    }
    if (!((!final_time || (*final_time > 0 && std::isfinite(*final_time))) &&
          (!time_step || (*time_step > 0 && std::isfinite(*time_step))))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the final time and the time step must be positive and finite"));
    }
    // a window needs two multiples of the step below the final time
    if (!(!time_step || !final_time || *final_time >= 3 * *time_step)) {
        CORA_FAIL(Error::wrong_value, "the final time " + std::to_string(*final_time) +
                                          " must be at least three time steps of " +
                                          std::to_string(*time_step));
    }
    if (!(!domain || !dimension || domain->dim() == *dimension)) {
        CORA_FAIL(Error::dimension_mismatch, "the domain has dimension " +
                                                 std::to_string(domain->dim()) + ", not " +
                                                 std::to_string(*dimension));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Stl Stl::generate_random(Rng &rng, std::optional<int64_t> dimension,
                         std::optional<int64_t> nr_operators, std::optional<int64_t> nested_ops,
                         std::optional<double> final_time, std::optional<double> time_step,
                         const std::optional<sets::Interval> &domain) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(dimension, nr_operators, nested_ops, final_time, time_step, domain);
    }

    // 1. the dimension and the number of operators, given or drawn
    const int64_t n = dimension ? *dimension : domain ? domain->dim() : aux_randi(rng, 10);
    const int64_t num_ops = nr_operators ? *nr_operators : aux_randi(rng, 10);
    // 2. the times: the final time, given or drawn, and the step
    const double t_final = aux_final_time(rng, final_time, time_step);
    Draw d{&rng, t_final, time_step, nested_ops, t_final};
    // 3. the predicates over x1, ..., xn
    std::vector<Stl> list = aux_predicates(rng, StlExpr::variables("x", n), num_ops, domain);
    // 4. the operators on them: the first entry of the list is the formula
    return aux_combine(d, std::move(list), num_ops);
}

} // namespace cora::specification

// ---------------------------------------  END OF CODE  ---------------------------------------- //
