// test_lean_trajectory - CORA.cpp's trajectories against the oracle's global.trajectory
//
// The constructor (time points, sampling time, constant steps, counts and its checks),
// from_points, points_at, initial_state, data_points (finite differences), uniform_time_step
// (linear interpolation) and concat (NaN padding) against TrajectoryFloat.lean, bit for bit at
// nearest. Seeded trajectories: inputs of K and K - 1 points, outputs, nearly uniform, uneven and
// late-starting time points, steps 1e-14 off the uniform one, states of one time point. Raising:
// a sampling time off the mean step, decreasing times, two initial states, data points of two
// realizations, parts of two sampling times; whether it raises is compared, not the message. A
// zero agrees up to its sign and a NaN up to its payload (the wire carries neither); display and
// operator<< print and are not compared.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/trajectory

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::dynamics::DataPoints;
using cora::dynamics::Trajectory;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entries of `data` from `offset` with the shape from axis `axis` on, as nested lists.
Json aux_nested(const std::vector<double> &data, const std::vector<int64_t> &shape,
                std::size_t axis, std::size_t &offset) {
    if (axis + 1 == shape.size()) {
        std::vector<double> leaf(data.begin() + std::ptrdiff_t(offset),
                                 data.begin() + std::ptrdiff_t(offset + std::size_t(shape[axis])));
        offset += std::size_t(shape[axis]);
        return cora::lean::wire_scalars(leaf);
    }
    Json out = Json::array();
    for (int64_t i = 0; i < shape[axis]; ++i) {
        out.push(aux_nested(data, shape, axis + 1, offset));
    }
    return out;
}

/// The tensor as nested lists.
Json aux_wire(const Tensor &a) {
    std::size_t offset = 0;
    return aux_nested(a.data(), a.shape(), 0, offset);
}

/// The scalars of nested lists, in order.
void aux_flatten(const Json &j, std::vector<double> &out) {
    if (j.size() > 0 && j[0].kind != Json::Kind::array) {
        for (const double x : cora::lean::read_scalars(j)) {
            out.push_back(x);
        }
        return;
    }
    for (std::size_t i = 0; i < j.size(); ++i) {
        aux_flatten(j[i], out);
    }
}

/// Two doubles agree: the same bits, a zero up to its sign, a NaN up to its payload.
bool aux_same_value(double a, double b) {
    return (a == 0 && b == 0) || (std::isnan(a) && std::isnan(b)) || oracle::agree_value(a, b);
}

/// The entries of the tensor and of the oracle's nested lists agree.
void aux_check(const std::string &what, const Tensor &mine, const Json &theirs) {
    std::vector<double> flat;
    aux_flatten(theirs, flat);
    const std::vector<double> data = mine.data();
    bool same = flat.size() == data.size();
    if (!same) {
        std::cerr << "  " << what << ": " << data.size() << " entries, the oracle " << flat.size()
                  << "\n";
    }
    for (std::size_t i = 0; same && i < data.size(); ++i) {
        same = aux_same_value(data[i], flat[i]);
        if (!same) {
            std::cerr << "  " << what << " [" << i << "]: " << data[i] << " vs " << flat[i] << "\n";
        }
    }
    test::check(same, what + ": exactly the oracle's");
}

/// The time points agree.
void aux_check_times(const std::string &what, const std::vector<double> &mine, const Json &theirs) {
    aux_check(what, Tensor::from_data(mine, {int64_t(mine.size())}), theirs);
}

/// A trajectory as the oracle reads it.
struct Spec {
    std::optional<Tensor> u, x, y;
    std::vector<double> t;
    std::optional<double> time_step;
};

/// The spec for the wire.
Json aux_spec(const Spec &s) {
    Json j = Json::object();
    if (s.u) {
        j.set("u", aux_wire(*s.u));
    }
    if (s.x) {
        j.set("x", aux_wire(*s.x));
    }
    if (s.y) {
        j.set("y", aux_wire(*s.y));
    }
    j.set("t", cora::lean::wire_scalars(s.t));
    if (s.time_step) {
        j.set("timeStep", cora::lean::wire_scalar(*s.time_step));
    }
    return j;
}

/// CORA.cpp's result of f, or none if it raises.
template <class R>
std::optional<R> aux_try(const std::function<R()> &f) {
    try {
        return f();
    } catch (const cora::Error &) {
        // the oracle answers `raised`; whether both raise is compared
        return std::nullopt;
    }
}

/// The whole trajectory agrees with the oracle's `{t, timeStep, constant, M, S, K, u, x, y}`.
void aux_check_trajectory(const std::string &what, const Trajectory &T, const Json &theirs) {
    aux_check_times(what + " t", T.t(), theirs.at("t"));
    aux_check(what + " time step", Tensor::from_data({T.time_step()}, {1}),
              Json::array().push(theirs.at("timeStep")));
    test::check(T.constant_time_step() == theirs.at("constant").boolean, what + ": constant");
    test::check(std::to_string(T.num_trajectories()) == theirs.at("M").text &&
                    std::to_string(T.num_samples()) == theirs.at("S").text &&
                    std::to_string(T.num_steps()) == theirs.at("K").text,
                what + ": the counts");
    for (const auto &[name, mine] : {std::pair{"u", &T.u()}, {"x", &T.x()}, {"y", &T.y()}}) {
        test::check(mine->has_value() != theirs.at(name).is_null(), what + " " + name + ": given");
        if (mine->has_value()) {
            aux_check(what + " " + name, **mine, theirs.at(name));
        }
    }
}

/// All operations of one trajectory against the oracle; `parts` are joined after it.
void aux_compare(const std::string &what, const Spec &s, std::optional<double> uniform,
                 const std::vector<Spec> &parts = {}, bool derivatives = true) {
    // 1. the oracle's answer
    Json request = Json::object();
    request.set("op", "global.trajectory")
        .set("dtype", cora::lean::dtype())
        .set("T", aux_spec(s))
        .set("derivatives", derivatives)
        .set("uniform", uniform ? cora::lean::wire_scalar(*uniform) : Json());
    if (!parts.empty()) {
        Json ps = Json::array();
        for (const Spec &p : parts) {
            ps.push(aux_spec(p));
        }
        request.set("parts", ps);
    }
    const Json reply = cora::lean::call(request);
    // 2. the constructor: both raise, or both make the same trajectory
    const std::optional<Trajectory> T =
        aux_try<Trajectory>([&] { return Trajectory(s.u, s.x, s.y, s.t, s.time_step); });
    test::check(T.has_value() == (reply.find("raised") == nullptr), what + ": raises alike");
    if (!T) {
        return;
    }
    aux_check_trajectory(what, *T, reply.at("T"));
    // 3. the points of every time point, and the initial state
    for (const auto &[outputs, key] : {std::pair{false, "pointsAt"}, {true, "outputsAt"}}) {
        const std::optional<Tensor> &a = outputs ? T->y() : T->x();
        for (int64_t k = 0; a && k < a->shape()[2]; ++k) {
            aux_check(what + " " + key + " " + std::to_string(k), T->points_at(k, outputs),
                      reply.at(key)[std::size_t(k)]);
        }
    }
    if (T->x()) {
        aux_check(what + " initial state", T->initial_state(), reply.at("initialState"));
    }
    // 4. the data points
    const std::optional<DataPoints> P =
        aux_try<DataPoints>([&] { return T->data_points(derivatives); });
    const Json &dp = reply.at("dataPoints");
    test::check(P.has_value() == (dp.find("raised") == nullptr),
                what + ": data points raise alike");
    if (P) {
        aux_check(what + " data x", P->x, dp.at("x"));
        aux_check(what + " data x next", P->x_next, dp.at("xNext"));
        if (derivatives) {
            aux_check(what + " data dx", P->dx, dp.at("dx"));
        }
        if (T->u()) {
            aux_check(what + " data u", P->u, dp.at("u"));
        }
    }
    // 5. the uniform time step
    const std::optional<Trajectory> U =
        aux_try<Trajectory>([&] { return T->uniform_time_step(uniform); });
    test::check(U.has_value() == (reply.at("uniform").find("raised") == nullptr),
                what + ": uniform raises alike");
    if (U) {
        aux_check_trajectory(what + " uniform", *U, reply.at("uniform"));
    }
    // 6. the parts joined after it
    if (!parts.empty()) {
        const std::optional<Trajectory> C = aux_try<Trajectory>([&] {
            std::vector<Trajectory> all{*T};
            for (const Spec &p : parts) {
                all.emplace_back(p.u, p.x, p.y, p.t, p.time_step);
            }
            return Trajectory::concat(all);
        });
        test::check(C.has_value() == (reply.at("concat").find("raised") == nullptr),
                    what + ": concat raises alike");
        if (C) {
            aux_check_trajectory(what + " concat", *C, reply.at("concat"));
        }
    }
}

/// A random array of the shape, entries in [-2, 2).
Tensor aux_random(oracle::Random &rnd, const std::vector<int64_t> &shape) {
    int64_t count = 1;
    for (const int64_t s : shape) {
        count *= s;
    }
    std::vector<double> data(std::size_t(count), 0.0);
    for (double &x : data) {
        x = rnd.uniform(-2.0, 2.0);
    }
    return Tensor::from_data(data, cora::Shape(shape));
}

/// Time points i dt plus noise of the scale `noise`, from 0.
std::vector<double> aux_times(oracle::Random &rnd, int64_t K, double dt, double noise) {
    std::vector<double> t(std::size_t(K), 0.0);
    for (std::size_t i = 1; i < t.size(); ++i) {
        t[i] = double(i) * dt + rnd.uniform(0.0, noise);
    }
    return t;
}

/// States (M, S, K, n) whose realizations share the initial state.
Tensor aux_states(oracle::Random &rnd, int64_t M, int64_t S, int64_t K, int64_t n) {
    Tensor x = aux_random(rnd, {M, 1, K, n});
    if (S == 1) {
        return x;
    }
    std::vector<Tensor> realizations{x};
    for (int64_t s = 1; s < S; ++s) {
        realizations.push_back(
            Tensor::concat({x.slice(2, 0, 1), aux_random(rnd, {M, 1, K - 1, n})}, 2));
    }
    return Tensor::concat(realizations, 1);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.trajectory", [](oracle::Random &rnd) {
        // 1. nearly uniform times: inputs of K points, outputs, a shorter part joined
        const std::vector<double> t1 = aux_times(rnd, 6, 0.1, 1e-8);
        const Spec a{aux_random(rnd, {2, 6, 1}), aux_states(rnd, 2, 1, 6, 2),
                     aux_random(rnd, {2, 1, 6, 1}), t1, std::nullopt};
        const Spec part{aux_random(rnd, {1, 3, 1}),
                        aux_states(rnd, 1, 1, 3, 2),
                        aux_random(rnd, {1, 1, 3, 1}),
                        {},
                        0.1};
        aux_compare("near uniform", a, 0.07, {part});
        aux_compare("near uniform, own step", a, std::nullopt, {part});
        // 2. uneven times, inputs of K - 1 points, a part of initial states only
        const Spec b{aux_random(rnd, {3, 4, 2}), aux_states(rnd, 3, 1, 5, 3), std::nullopt,
                     aux_times(rnd, 5, 0.25, 0.2), std::nullopt};
        aux_compare("uneven", b, 0.1, {}, true);
        aux_compare("uneven, no derivatives", b, 0.3, {}, false);
        // 3. times from the sampling time, states of one time point, two realizations
        aux_compare(
            "from the step",
            Spec{aux_random(rnd, {2, 5, 1}), aux_random(rnd, {2, 1, 1, 2}), std::nullopt, {}, 0.2},
            0.15);
        aux_compare("kept uniform",
                    Spec{std::nullopt, aux_states(rnd, 2, 1, 5, 2), std::nullopt, {}, 0.2}, 0.2);
        // steps 1e-14 off the uniform one (not kept), and times from 0.3 (extrapolated to 0)
        std::vector<double> off(5, 0.0), late(4, 0.0);
        for (std::size_t i = 0; i < off.size(); ++i) {
            off[i] = double(i) * 0.2 + double(i) * 1e-14;
        }
        for (std::size_t i = 0; i < late.size(); ++i) {
            late[i] = 0.3 + double(i) * 0.25;
        }
        aux_compare(
            "steps off by 1e-14",
            Spec{std::nullopt, aux_states(rnd, 1, 1, 5, 2), std::nullopt, off, std::nullopt}, 0.2);
        aux_compare("late start",
                    Spec{aux_random(rnd, {1, 4, 1}), aux_states(rnd, 1, 1, 4, 2), std::nullopt,
                         late, std::nullopt},
                    0.2);
        aux_compare("two realizations",
                    Spec{std::nullopt, aux_states(rnd, 2, 2, 4, 2), std::nullopt, {}, 0.5}, 0.2);
        // 4. the raising cases
        aux_compare(
            "step off the mean",
            Spec{std::nullopt, aux_states(rnd, 1, 1, 3, 1), std::nullopt, {0.0, 0.1, 0.2}, 0.3},
            std::nullopt);
        aux_compare("decreasing times",
                    Spec{std::nullopt,
                         aux_states(rnd, 1, 1, 3, 1),
                         std::nullopt,
                         {0.0, 0.2, 0.1},
                         std::nullopt},
                    std::nullopt);
        aux_compare("two initial states",
                    Spec{std::nullopt, aux_random(rnd, {1, 2, 3, 1}), std::nullopt, {}, 0.1},
                    std::nullopt);
        aux_compare("parts of two steps", a, std::nullopt,
                    {Spec{std::nullopt, aux_states(rnd, 1, 1, 3, 2), std::nullopt, {}, 0.2}});
    });
    // 5. from_points: the points of every time point as states
    oracle::run("global.trajectory", [](oracle::Random &rnd) {
        const std::vector<Tensor> points{rnd.matrix(3, 2), rnd.matrix(3, 2), rnd.matrix(3, 2)};
        Json request = Json::object();
        Json ps = Json::array();
        for (const Tensor &P : points) {
            ps.push(aux_wire(P));
        }
        request.set("op", "global.trajectory")
            .set("dtype", cora::lean::dtype())
            .set("T",
                 aux_spec(Spec{std::nullopt, aux_states(rnd, 1, 1, 2, 1), std::nullopt, {}, 0.1}))
            .set("points", ps);
        const Json reply = cora::lean::call(request);
        aux_check("from points", *Trajectory::from_points(points, {}, 0.1).x(),
                  reply.at("fromPoints"));
    });
    return test::finish("lean trajectory");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
