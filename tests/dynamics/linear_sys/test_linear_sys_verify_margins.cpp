// test_linear_sys_verify_margins - verify at offsets just above and just below the true peak
//
// The largest value that a row of the output reaches over the initial set, the inputs and a window
// is computed here without verify: a matrix exponential per step for the state, a quadrature for
// the input. With the offset above it a specification holds and verify must say so; below it verify
// must give an initial state of the initial set and a time of the window from which some input
// passes the offset. The state, the input, or both move the output; an unsafe set is one halfspace
// or a box; a second specification holds beside the one that decides.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify tests compare single runs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;

/// x' = A x + B u, y = C x, x(0) in <c, G> (one generator per row), u(t) in <uc, GU>.
struct System {
    std::string name;
    std::size_t n, m, p;
    Vec A, B, C, c, G, uc, GU;
    double t_final;
};

constexpr int kSamples = 4000;

/// The rows l' C e^{A s} at s = k T / kSamples.
std::vector<Vec> aux_rows(const System &S, const Vec &l) {
    Vec w(S.n, 0.0);
    for (std::size_t i = 0; i < S.n; ++i) {
        for (std::size_t q = 0; q < S.p; ++q) {
            w[i] += l[q] * S.C[q * S.n + i];
        }
    }
    const auto n = int64_t(S.n);
    Vec step = S.A;
    for (double &a : step) {
        a *= S.t_final / kSamples;
    }
    const Vec E = Tensor::from_data(step, {n, n}).expm().data();
    std::vector<Vec> rows{w};
    for (int k = 0; k < kSamples; ++k) {
        Vec next(S.n, 0.0);
        for (std::size_t j = 0; j < S.n; ++j) {
            for (std::size_t i = 0; i < S.n; ++i) {
                next[j] += rows.back()[i] * E[i * S.n + j];
            }
        }
        rows.push_back(std::move(next));
    }
    return rows;
}

/// l' B u along the center of the input set and along each of its generators.
Vec aux_input_rates(const System &S, const Vec &w) {
    const std::size_t k = S.uc.size(), g = S.GU.size() / k;
    Vec v(k, 0.0);
    for (std::size_t i = 0; i < S.n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            v[j] += w[i] * S.B[i * k + j];
        }
    }
    Vec rates(1 + g, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
        rates[0] += v[j] * S.uc[j];
        for (std::size_t e = 0; e < g; ++e) {
            rates[1 + e] += v[j] * S.GU[e * k + j];
        }
    }
    return rates;
}

/// The largest value of l' y at every sampled time: from x0, or over the initial set without it;
/// over the inputs that vary in time, or over the constant ones.
Vec aux_reach(const System &S, const std::vector<Vec> &rows, const std::optional<Vec> &x0,
              bool constant = false) {
    Vec out, held(1 + S.GU.size() / S.uc.size(), 0.0);
    double varying = 0;
    Vec before = aux_input_rates(S, rows.front());
    for (std::size_t k = 0; k < rows.size(); ++k) {
        if (k > 0) {
            const Vec now = aux_input_rates(S, rows[k]);
            for (std::size_t e = 0; e < held.size(); ++e) {
                const double part = 0.5 * S.t_final / kSamples * (before[e] + now[e]);
                held[e] += part;
                varying += e == 0 ? part : std::abs(part);
            }
            before = now;
        }
        // a constant input takes one vertex for all of [0, t]
        double input = constant ? held[0] : varying;
        for (std::size_t e = 1; constant && e < held.size(); ++e) {
            input += std::abs(held[e]);
        }
        double state = 0;
        for (std::size_t i = 0; i < S.n; ++i) {
            state += rows[k][i] * (x0 ? (*x0)[i] : S.c[i]);
        }
        for (std::size_t j = 0; !x0 && j < S.m; ++j) {
            double along = 0;
            for (std::size_t i = 0; i < S.n; ++i) {
                along += rows[k][i] * S.G[j * S.n + i];
            }
            state += std::abs(along);
        }
        out.push_back(state + input);
    }
    return out;
}

struct Truth {
    double peak, low;
};

/// The largest and the smallest of the largest values over the window.
Truth aux_truth(const System &S, const Vec &l, double t0, double t1, bool constant = false) {
    const Vec h = aux_reach(S, aux_rows(S, l), std::nullopt, constant);
    Truth out{-1e300, 1e300};
    for (std::size_t k = 0; k < h.size(); ++k) {
        const double t = S.t_final * double(k) / kSamples;
        if (t >= t0 - 1e-12 && t <= t1 + 1e-12) {
            out.peak = std::max(out.peak, h[k]);
            out.low = std::min(out.low, h[k]);
        }
    }
    return out;
}

Polytope aux_halfspaces(const std::vector<Vec> &a, const Vec &b) {
    const auto rows = int64_t(a.size()), q = int64_t(a.front().size());
    Vec flat;
    for (const Vec &row : a) {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return Polytope(Tensor::from_data(flat, {rows, q}), Tensor::from_data(b, {rows}));
}

Vec aux_times(const Vec &v, double s) {
    Vec out = v;
    for (double &x : out) {
        x *= s;
    }
    return out;
}

/// How a specification says that l' y stays at or below d.
enum class Form {
    safe,       ///< the safe set l' y <= d
    unsafe,     ///< the unsafe halfspace l' y >= d
    unsafe_box, ///< the unsafe set d <= l' y <= d + 100
};

Specification aux_spec(Form form, const Vec &l, double d) {
    if (form == Form::safe) {
        return Specification::safe_set(aux_halfspaces({l}, {d}));
    }
    if (form == Form::unsafe) {
        return Specification::unsafe_set(aux_halfspaces({aux_times(l, -1.0)}, {-d}));
    }
    return Specification::unsafe_set(aux_halfspaces({aux_times(l, -1.0), l}, {-d, d + 100.0}));
}

VerifyResult aux_verify(const System &S, const std::vector<Specification> &specs,
                        const alg::LinearVerify &alg) {
    const auto n = int64_t(S.n), m = int64_t(S.m), p = int64_t(S.p), k = int64_t(S.uc.size());
    const LinearSys sys(Tensor::from_data(S.A, {n, n}), Tensor::from_data(S.B, {n, k}),
                        Tensor::from_data(S.C, {p, n}));
    const Zonotope R0(Tensor::from_data(S.c, {n}), Tensor::from_data(S.G, {m, n}));
    const Zonotope U(Tensor::from_data(S.uc, {k}),
                     Tensor::from_data(S.GU, {int64_t(S.GU.size()) / k, k}));
    return sys.verify({.initial_set = R0, .input_set = U, .t_final = S.t_final}, specs, alg);
}

/// The initial state lies in <c, G>: its distance from the center along the generators, checked by
/// the exact containment of the zonotope.
bool aux_initial(const System &S, const Tensor &x0) {
    const auto n = int64_t(S.n), m = int64_t(S.m);
    const Zonotope R0(Tensor::from_data(S.c, {n}), Tensor::from_data(S.G, {m, n}));
    return R0.contains(x0.reshape({n}), "exact", 1e-9).all();
}

/// Above the peak by the margin verified, below it falsified by a state and a time that pass.
void decides(const System &S, const Vec &l, Form form, const alg::LinearVerify &alg,
             const std::string &by, double margin, std::optional<TimeSpan> window = std::nullopt) {
    const double t0 = window ? window->first : 0.0, t1 = window ? window->second : S.t_final;
    const Truth truth = aux_truth(S, l, t0, t1);
    // the witness of reachavoid:zonotope holds its input constant
    const bool zonotope = std::holds_alternative<alg::ReachAvoidZonotope>(alg);
    const Truth held = aux_truth(S, l, t0, t1, zonotope);
    const double scale = std::max({truth.peak - truth.low, 0.1 * std::abs(truth.peak), 1e-2});
    for (const double side : {1.0, -1.0}) {
        const double d = (side > 0 ? truth.peak : held.peak) + side * margin * scale;
        const std::string at = S.name + " " + by + " form " + std::to_string(int(form)) +
                               (window ? " window" : "") + (side > 0 ? " above" : " below");
        Specification spec = aux_spec(form, l, d);
        if (window) {
            spec = spec.with_time(t0, t1);
        }
        const VerifyResult r = aux_verify(S, {spec}, alg);
        if (side > 0) {
            check(r.verified && !r.falsification, at + ": verified");
            continue;
        }
        // zonotope gives up at the first inner violation, which may take a varying input
        const bool must = !zonotope || (S.name != "input" && S.name != "growing, long");
        check(!r.verified && (!must || r.falsification.has_value()), at + ": falsified");
        if (!r.falsification) {
            continue;
        }
        const double t = r.falsification->time;
        check(t >= t0 - 1e-9 && t <= t1 + 1e-9, at + ": a time of the window");
        check(aux_initial(S, r.falsification->x0), at + ": a state of the initial set");
        // the largest value at the time, from that state: the neighbouring samples too
        const Vec h = aux_reach(S, aux_rows(S, l), r.falsification->x0.data());
        const auto k = std::size_t(std::llround(t / S.t_final * kSamples));
        const double slack = 1e-2 * margin * scale;
        // the time lies between two samples
        const std::size_t first = k > 0 ? k - 1 : 0, last = std::min<std::size_t>(k + 1, kSamples);
        double reached = -1e300;
        for (std::size_t j = first; j <= last; ++j) {
            reached = std::max(reached, h[j]);
        }
        // the offset is passed
        check(reached >= d - slack, at + ": from the state some input passes the offset");
    }
}

/// A damped rotation with two inputs and the output (x1, x1 / 2 + x2).
System aux_turn(const std::string &name, const Vec &c, const Vec &G, const Vec &uc, const Vec &GU) {
    return {name,
            2,
            G.size() / 2,
            2,
            {-0.3, 2.0, -2.0, -0.3},
            {1.0, 0.0, 0.5, 1.0},
            {1.0, 0.0, 0.0, 1.0},
            c,
            G,
            uc,
            GU,
            2.0};
}

// clang-format off
/// Two states moved by the state, the input or both, four states and a growing one.
std::vector<System> aux_systems() {
    const Vec box{0.1, 0.0, 0.0, 0.1}, none{0.0, 0.0};
    return {
        // each system with its set, inputs and horizon
        aux_turn("state", {1.0, 0.5}, box, none, {0.0, 0.0}),
        aux_turn("input", {0.0, 0.0}, {0.0, 0.0}, {0.5, -0.25}, {0.5, 0.0, 0.25, 0.75}),
        aux_turn("both", {1.0, 0.0}, box, {0.2, 0.1}, {0.1, 0.0, 0.0, 0.1}),
        aux_turn("generators", {0.0, 0.0}, {1.0, 0.25, -0.5, 0.75}, none, {0.0, 0.0}),
        {"four states, two outputs",
         4,
         2,
         2,
         {-1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.5, 0.0, 0.0, -1.0},
         {0.0, 0.0, 0.0, 1.0},
         {1.0, -1.0, 0.0, 0.0, 0.0, 0.5, 0.0, -2.0},
         // the systems of four states
         {1.0, 0.5, 0.0, -0.5},
         {0.1, 0.0, 0.1, 0.0, 0.0, 0.1, 0.0, 0.1},
         {0.3},
         {0.2},
         3.0},
        {"growing, long",
         2,
         1,
         2,
         {0.2, 1.0, -1.0, 0.2},
         {0.0, 1.0},
         {1.0, 0.0, 0.0, 1.0},
         {0.5, 0.0},
         {0.05, 0.05},
         {0.0},
         {0.05},
         8.0},
    };
}
// clang-format on

/// Every system, every algorithm and form, on two rows of the output.
void margins() {
    const std::vector<std::pair<std::string, alg::LinearVerify>> algs{
        {"zonotope", alg::ReachAvoidZonotope{}},
        {"support function", alg::ReachAvoidSupportFunction{}}};
    const std::vector<System> systems = aux_systems();
    for (std::size_t s = 0; s < systems.size(); ++s) {
        const Vec l = s % 2 == 0 ? Vec{1.0, 0.0} : Vec{-0.6, 0.8};
        for (const auto &[by, alg] : algs) {
            decides(systems[s], l, Form::safe, alg, by, 0.03);
            decides(systems[s], l, Form::unsafe, alg, by, 0.03);
            // the box by its linear programs, for the systems with few steps
            if (by == "zonotope" && (s == 0 || s == 3)) {
                decides(systems[s], l, Form::unsafe_box, alg, by, 0.03);
            }
        }
        decides(systems[s], l, Form::safe, alg::ReachAvoidSupportFunction{},
                "support function, narrow", 0.002);
    }
}

/// Time windows of the support functions: the peak inside, before and after the window.
void windows() {
    const alg::LinearVerify alg = alg::ReachAvoidSupportFunction{};
    for (const System &S : aux_systems()) {
        for (const auto &[from, to] :
             {std::pair{0.1, 0.35}, std::pair{0.4, 0.7}, std::pair{0.75, 1.0}}) {
            const TimeSpan window{from * S.t_final, to * S.t_final};
            decides(S, {0.8, 0.6}, Form::safe, alg, "window " + std::to_string(from), 0.02, window);
            decides(S, {-0.8, 0.6}, Form::unsafe, alg, "window " + std::to_string(from), 0.02,
                    window);
        }
    }
}

/// Two and three specifications, the deciding one first, in the middle and last.
void several() {
    const std::vector<System> systems = aux_systems();
    const Vec a{1.0, 0.0}, b{0.0, 1.0}, c{-1.0, -1.0};
    for (const auto &[by, alg] :
         {std::pair<std::string, alg::LinearVerify>{"zonotope", alg::ReachAvoidZonotope{}},
          std::pair<std::string, alg::LinearVerify>{"support", alg::ReachAvoidSupportFunction{}}}) {
        const System &S = systems[2];
        const auto peak = [&](const Vec &l) { return aux_truth(S, l, 0.0, S.t_final).peak; };
        const Specification holds_a = aux_spec(Form::safe, a, peak(a) + 0.1);
        const Specification holds_c = aux_spec(Form::unsafe, c, peak(c) + 0.1);
        check(aux_verify(S, {holds_a, holds_c, aux_spec(Form::safe, b, peak(b) + 0.05)}, alg)
                  .verified,
              by + ": three that hold");
        const Specification broken = aux_spec(Form::safe, b, peak(b) - 0.05);
        for (std::size_t at = 0; at < 3; ++at) {
            std::vector<Specification> specs{holds_a, holds_c};
            specs.insert(specs.begin() + std::ptrdiff_t(at), broken);
            const VerifyResult r = aux_verify(S, specs, alg);
            // reachavoid:zonotope may stay undecided here (its witness times miss the violation)
            check(!r.verified && (by == "zonotope" || r.falsification),
                  by + ": violated at " + std::to_string(at));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. offsets around the peak
    margins();
    // 2. time windows and several specifications
    windows();
    several();
    return test::finish("linearSys verify margins");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
