// test_lean_output_models - runs and general output models of discrete-time systems vs CORALean
//
// simulate and general_output_model of LinearSysDT, LinearARX, NonlinearSysDT and NonlinearARX,
// LinearARX::reach, NonlinearARX::nonlinear_sys_dt and LinearSys::nonlinear_sys against the
// oracle's ops, bit for bit at nearest: every state, output and coefficient of seeded systems, with
// and without inputs. The oracle's boxes are points at nearest; both ends are compared. CORA.cpp
// stacks the oracle's matrices (the window of an ARX model, the blocks of the past outputs): the
// test builds the same stacks, without arithmetic.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@linearSysDT/simulate.m
// ORACLE: contDynamics/@linearSysDT/computeGO.m
// ORACLE: contDynamics/@linearARX/simulate.m
// ORACLE: contDynamics/@linearARX/computeGO.m
// ORACLE: contDynamics/@linearARX/reach.m
// ORACLE: contDynamics/@nonlinearSysDT/simulate.m
// ORACLE: contDynamics/@nonlinearSysDT/computeGO.m
// ORACLE: contDynamics/@nonlinearARX/simulate.m
// ORACLE: contDynamics/@nonlinearARX/computeGO.m
// ORACLE: contDynamics/@nonlinearARX/nonlinearSysDT.m
// ORACLE: contDynamics/@linearSys/nonlinearSys.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_arx/linear_arx.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/algorithms/isconform_brute_force.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_arx/nonlinear_arx.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Numbers = std::vector<double>;


// The requests ------------------------------------------------------------------------------------

/// The matrix (r, c) of the numbers, row by row, in wire form.
Json aux_matrix(const Numbers &values, int64_t rows, int64_t cols) {
    Json data = Json::array();
    for (const double v : values) {
        data.push(cora::lean::Tensor::encode(v));
    }
    Json j = Json::object();
    j.set("rows", rows).set("cols", cols).set("data", std::move(data));
    return j;
}

Json aux_matrix(const Tensor &M) {
    const std::vector<int64_t> s = M.shape();
    return aux_matrix(M.data(), s[s.size() - 2], s[s.size() - 1]);
}

Json aux_column(const Tensor &v) {
    const Numbers values = v.data();
    return aux_matrix(values, int64_t(values.size()), 1);
}

/// The box [v, v] of the point v.
Json aux_point_box(const Tensor &v) {
    Json j = Json::object();
    j.set("inf", aux_column(v)).set("sup", aux_column(v));
    return j;
}

/// A request of the op at nearest.
Json aux_request(const std::string &op) {
    Json j = Json::object();
    j.set("op", op).set("dtype", cora::lean::dtype());
    return j;
}

/// The trees of the expressions, the variables from `states` on the inputs.
Json aux_trees(const std::vector<Expr> &f, int64_t states) {
    Json out = Json::array();
    for (const Expr &e : f) {
        out.push(Json::parse(
            e.to_json(int(states), [](double v) { return cora::lean::Tensor::encode(v); })));
    }
    return out;
}


// The replies -------------------------------------------------------------------------------------

/// The numbers of a matrix or a column of the reply.
Numbers aux_numbers(const Json &j) {
    return cora::lean::read_scalars(j.kind == Json::Kind::array ? j : j.at("data"));
}

/// The values from .. from + count.
Numbers aux_part(const Numbers &v, std::size_t from, std::size_t count) {
    return Numbers(v.begin() + std::ptrdiff_t(from), v.begin() + std::ptrdiff_t(from + count));
}

void aux_append(Numbers &to, const Numbers &from) { to.insert(to.end(), from.begin(), from.end()); }

/// CORA.cpp's numbers against the oracle's.
void aux_check(const std::string &what, const Numbers &mine, const Numbers &theirs) {
    test::check(mine.size() == theirs.size(), what + ": as many numbers as the oracle (" +
                                                  std::to_string(mine.size()) + " and " +
                                                  std::to_string(theirs.size()) + ")");
    for (std::size_t i = 0; i < mine.size() && i < theirs.size(); ++i) {
        oracle::check(what + " entry " + std::to_string(i), mine[i] + 0.0, theirs[i] + 0.0);
    }
}

/// CORA.cpp's numbers against a box of the reply, both of its ends.
void aux_check_box(const std::string &what, const Numbers &mine, const Json &box) {
    aux_check(what + " inf", mine, aux_numbers(box.at("inf")));
    aux_check(what + " sup", mine, aux_numbers(box.at("sup")));
}

/// CORA.cpp's numbers against a list of boxes, one after the other.
void aux_check_boxes(const std::string &what, const Numbers &mine, const Json &list) {
    for (const std::string end : {"inf", "sup"}) {
        Numbers theirs;
        for (std::size_t k = 0; k < list.size(); ++k) {
            aux_append(theirs, aux_numbers(list[k].at(end)));
        }
        aux_check(what + " " + end, mine, theirs);
    }
}

/// CORA.cpp's numbers against a list of lists of boxes, one after the other.
void aux_check_nested(const std::string &what, const Numbers &mine, const Json &lists) {
    for (const std::string end : {"inf", "sup"}) {
        Numbers theirs;
        for (std::size_t k = 0; k < lists.size(); ++k) {
            for (std::size_t j = 0; j < lists[k].size(); ++j) {
                aux_append(theirs, aux_numbers(lists[k][j].at(end)));
            }
        }
        aux_check(what + " " + end, mine, theirs);
    }
}

/// The entry `run` of the leading dimension of a batch.
Numbers aux_run_of(const Tensor &batch, int64_t run) { return batch.slice(0, run, run + 1).data(); }


// Linear systems ----------------------------------------------------------------------------------

void aux_linear_sys_dt(oracle::Random &rnd, int64_t n, int64_t m, bool noise) {
    const std::string at = " n" + std::to_string(n) + " m" + std::to_string(m);
    const int64_t K = 5, M = 2, q = 2, r = noise ? 2 : 0, s = noise ? 1 : 0;
    const double dt = 0.5;
    const Tensor A = rnd.matrix(n, n) * 0.5, C = rnd.matrix(q, n), x0 = rnd.matrix(M, n);
    const Tensor B = m > 0 ? rnd.matrix(n, m) : Tensor(), D = m > 0 ? rnd.matrix(q, m) : Tensor();
    const Tensor c = rnd.matrix(n, 1), k = rnd.matrix(q, 1);
    const Tensor E = noise ? rnd.matrix(n, r) : Tensor(), F = noise ? rnd.matrix(q, s) : Tensor();
    // 1. the system with offsets, noise and input matrices where asked for
    const auto opt = [](bool some, const Tensor &t) {
        return some ? std::optional<Tensor>(t) : std::nullopt;
    };
    const LinearSysDT sys(A, opt(m > 0, B), c.squeeze(-1), C, opt(m > 0, D), k.squeeze(-1),
                          opt(noise, E), opt(noise, F), dt);
    // 2. its runs, against the op run by run
    const Tensor u = m > 0 ? rnd.matrix(K, m) : Tensor();
    const Tensor w = noise ? rnd.matrix(K - 1, r) : Tensor();
    const Tensor v = noise ? rnd.matrix(K, s) : Tensor();
    const Trajectory T =
        sys.simulate(x0, double(K - 1) * dt, opt(m > 0, u), opt(noise, w), opt(noise, v));
    // the fields that simulate and computeGO share
    const auto request = [&](const std::string &op) {
        Json j = aux_request(op);
        j.set("A", aux_matrix(A)).set("C", aux_matrix(C)).set("K", K);
        if (m > 0) {
            j.set("B", aux_matrix(B)).set("D", aux_matrix(D));
        }
        return j;
    };
    for (int64_t run = 0; run < M; ++run) {
        Json j = request("linearSysDT.simulate");
        j.set("c", aux_column(c)).set("k", aux_column(k));
        j.set("x0", aux_column(x0.slice(0, run, run + 1)));
        if (m > 0) {
            j.set("u", aux_matrix(u));
        }
        if (noise) {
            j.set("E", aux_matrix(E)).set("F", aux_matrix(F));
            j.set("w", aux_matrix(w)).set("v", aux_matrix(v));
        }
        const Json reply = cora::lean::call(j);
        aux_check_boxes("linearSysDT x" + at, aux_run_of(*T.x(), run), reply.at("x"));
        aux_check_boxes("linearSysDT y" + at, aux_run_of(*T.y(), run), reply.at("y"));
    }
    // the nominal runs of the model: those of the oracle without disturbances and noise
    const GeneralOutputModel N = sys.general_output_model(
        K, x0,
        m > 0 ? std::optional<Tensor>(u.expand_dims(0).broadcast_to(Shape{M, K, m}))
              : std::nullopt);
    for (int64_t run = 0; run < M; ++run) {
        Json j = request("linearSysDT.simulate");
        j.set("c", aux_column(c)).set("k", aux_column(k));
        j.set("x0", aux_column(x0.slice(0, run, run + 1)));
        if (m > 0) {
            j.set("u", aux_matrix(u));
        }
        aux_check_boxes("linearSysDT G.y" + at, aux_run_of(*N.y, run), cora::lean::call(j).at("y"));
        // CORA.cpp's states end one step later, the last input held
        if (m > 0) {
            Numbers rows = u.data();
            aux_append(rows, aux_part(rows, std::size_t((K - 1) * m), std::size_t(m)));
            j.set("u", aux_matrix(rows, K + 1, m));
        }
        j.set("K", K + 1);
        const Json reply = cora::lean::call(j);
        aux_check_boxes("linearSysDT G.x" + at, aux_run_of(*N.x, run), reply.at("x"));
    }
    // the maps of the general output model
    const GeneralOutputModel G = sys.general_output_model(K);
    const Json reply = cora::lean::call(request("linearSysDT.computeGO"));
    aux_check_boxes("linearSysDT G.A" + at, G.A.data(), reply.at("A"));
    aux_check_nested("linearSysDT G.B" + at, m > 0 ? G.B.data() : Numbers{}, reply.at("B"));
    aux_check_boxes("linearSysDT G.C" + at, G.C.data(), reply.at("C"));
    aux_check_nested("linearSysDT G.D" + at, m > 0 ? G.D.data() : Numbers{}, reply.at("D"));
}

/// isconform of a run at rest but for the two outputs at its second point, each measured or not:
/// it conforms where the oracle finds every measured output in the box of the outputs there.
void aux_isconform() {
    const Tensor I = Tensor::eye(2), zero = Tensor::zeros({2});
    const LinearSysDT sys(I * 0.5, Tensor({{1.0}, {0.0}}), zero, I, std::nullopt, zero, I, I, 0.1);
    ReachProblem<> sets;
    sets.initial_set = sets::Zonotope(zero, I * 0.1);
    sets.input_set = sets::Zonotope(Tensor({0.0}), Tensor({{0.1}}));
    sets.disturbance_set = sets::Zonotope(zero, I * 0.01);
    sets.noise_set = sets::Zonotope(zero, I * 0.01);
    // the radii at the second point: x0 halved, the input on the first state, disturbance and noise
    const Numbers radius{0.05 + 0.1 + 0.01 + 0.01, 0.05 + 0.01 + 0.01};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const Numbers &y : {Numbers{0.0, 0.0},
                             {0.1, 0.1},
                             {0.1, nan},
                             {nan, 0.1},
                             {0.2, nan},
                             {nan, 0.05},
                             {nan, 50.0}}) {
        // the oracle on each measured output, then the run with both
        bool theirs = true;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const cora::lean::Zonotope box(
                sets::Zonotope(Tensor({0.0}), Tensor::from_data({radius[i]}, {1, 1})));
            theirs = theirs && (std::isnan(y[i]) ||
                                box.contains_box(cora::lean::Zonotope(sets::Zonotope(
                                    Tensor::from_data({y[i]}, {1}), Tensor::zeros({0, 1})))));
        }
        // one test case of three points, at rest but for the second
        const Trajectory suite(Tensor::zeros({1, 3, 1}), Tensor::zeros({1, 1, 1, 2}),
                               Tensor::from_data({0.0, 0.0, y[0], y[1], 0.0, 0.0}, {1, 1, 3, 2}),
                               {}, 0.1);
        const std::string at = " " + std::to_string(y[0]) + ", " + std::to_string(y[1]);
        test::check(sys.isconform(suite, sets).conform == theirs, "isconform dyn" + at);
        test::check(sys.isconform(suite, sets, alg::IsconformBruteForce{}).conform == theirs,
                    "isconform brute force" + at);
    }
}

void aux_linear_arx(oracle::Random &rnd, int64_t p, int64_t q, int64_t m) {
    const std::string at =
        " p" + std::to_string(p) + " q" + std::to_string(q) + " m" + std::to_string(m);
    const int64_t K = 6, M = 2;
    const double dt = 0.5;
    const Tensor A = rnd.matrix(p * q, q).reshape(Shape{p, q, q}) * 0.4;
    const Tensor B = rnd.matrix((p + 1) * q, m).reshape(Shape{p + 1, q, m});
    const LinearARX sys(A, B, dt);
    const Tensor y0 = rnd.matrix(M * p, q).reshape(Shape{M, p, q});
    const Tensor u = rnd.matrix(M * K, m).reshape(Shape{M, K, m});
    const Trajectory T = sys.simulate(y0, double(K - 1) * dt, u);
    // the matrices lag by lag, as the op reads them
    const auto request = [&](const std::string &op) {
        Json As = Json::array(), Bs = Json::array();
        for (int64_t i = 0; i < p; ++i) {
            As.push(aux_matrix(A.slice(0, i, i + 1).reshape(Shape{q, q})));
        }
        for (int64_t i = 0; i <= p; ++i) {
            Bs.push(aux_matrix(B.slice(0, i, i + 1).reshape(Shape{q, m})));
        }
        Json j = aux_request(op);
        j.set("A", std::move(As)).set("B", std::move(Bs)).set("K", K);
        return j;
    };
    for (int64_t run = 0; run < M; ++run) {
        Json j = request("linearARX.simulate");
        j.set("y0", aux_column(y0.slice(0, run, run + 1)));
        j.set("u", aux_matrix(u.slice(0, run, run + 1).reshape(Shape{K, m})));
        const Json reply = cora::lean::call(j);
        aux_check_boxes("linearARX y" + at, aux_run_of(*T.y(), run), reply.at("y"));
    }

    // the model: the oracle's C and D, and their stacks as the window's A and B
    const GeneralOutputModel G = sys.general_output_model(K, y0, u);
    const Json reply = cora::lean::call(request("linearARX.computeGO"));
    aux_check_boxes("linearARX G.C" + at, G.C.data(), reply.at("C"));
    aux_check_nested("linearARX G.D" + at, G.D.data(), reply.at("D"));
    for (const std::string end : {"inf", "sup"}) {
        Numbers windows, inputs;
        for (int64_t k = 0; k < K; ++k) {
            const bool full = k + 1 >= p;
            for (int64_t i = 0; i < p; ++i) {
                const std::size_t t = std::size_t(full ? k + 1 - p + i : 0);
                const Numbers c = aux_numbers(reply.at("C")[t].at(end));
                aux_append(windows, full ? c : Numbers(c.size(), 0.0));
            }
            for (int64_t j = 0; j < K; ++j) {
                for (int64_t i = 0; i < p; ++i) {
                    const std::size_t t = std::size_t(full ? k + 1 - p + i : 0);
                    const Numbers d = aux_numbers(reply.at("D")[t][std::size_t(j)].at(end));
                    aux_append(inputs, full ? d : Numbers(d.size(), 0.0));
                }
            }
        }
        aux_check("linearARX G.A" + at + " " + end, G.A.data(), windows);
        aux_check("linearARX G.B" + at + " " + end, G.B.data(), inputs);
    }
    // the nominal outputs are those of the run
    Numbers nominal = G.y->data();
    aux_check("linearARX G.y" + at, nominal, T.y()->data());

    // the reachable sets: with and without sets of the inputs and of the noise, and an input
    for (const int kind : {0, 1, 2, 3}) {
        Json j = request("linearARX.reach");
        ReachProblem<> problem;
        problem.t_final = double(K - 1) * dt;
        const auto set = [&](std::optional<cora::sets::Zonotope> &field, const std::string &name,
                             int64_t dim, int64_t gens) {
            field = cora::sets::Zonotope(rnd.point(dim), rnd.matrix(gens, dim) * 0.25);
            j.set(name, lean::Zonotope(*field).to_json());
        };
        set(problem.initial_set, "Y0", p * q, p * q + 1);
        if (kind != 0) {
            set(problem.input_set, "U", m, 2);
        }
        if (kind >= 2) {
            set(problem.noise_set, "V", q, 1);
            problem.input = rnd.matrix(K, m);
            j.set("u", aux_matrix(*problem.input));
        }
        if (kind == 3) {
            // one input for all time points
            const Tensor one = rnd.point(m);
            problem.input = one;
            j.set("u", aux_matrix(one.expand_dims(0).broadcast_to(Shape{K, m})));
        }
        // every set of the run
        const ReachSet<> R = sys.reach(problem);
        const Json sets = cora::lean::call(j);
        test::check(R.time_point.size() == sets.at("Y").size(), "linearARX reach length" + at);
        for (std::size_t k = 0; k < R.time_point.size(); ++k) {
            const std::string what =
                "linearARX reach" + at + " kind " + std::to_string(kind) + " k" + std::to_string(k);
            test::check(
                oracle::agree(what, R.time_point[k],
                              lean::Zonotope::from_json(cora::lean::dtype(), sets.at("Y")[k])),
                what);
        }
    }
}

void aux_linear_nonlinear_sys(oracle::Random &rnd, int64_t n) {
    const std::string at = " n" + std::to_string(n);
    const Tensor A = rnd.matrix(n, n), x = rnd.matrix(n, 1);
    const NonlinearSys sys = LinearSys(A).nonlinear_sys();
    Json j = aux_request("linearSys.nonlinearSys");
    j.set("A", aux_matrix(A)).set("X", aux_point_box(x));
    const Json reply = cora::lean::call(j);
    aux_check_box("nonlinear_sys f" + at, sys.dynamics(x.squeeze(-1)).data(), reply.at("Y"));
    aux_check_box("nonlinear_sys J" + at, sys.jacobian(x.squeeze(-1)).x.data(), reply.at("J"));
}


// Nonlinear systems -------------------------------------------------------------------------------

using Vars = std::vector<Expr>;

/// The variables first .. first + count - 1.
Vars aux_vars(int64_t first, int64_t count) {
    Vars out;
    for (int64_t i = 0; i < count; ++i) {
        out.push_back(Expr::var(int(first + i)));
    }
    return out;
}

void aux_nonlinear_sys_dt(oracle::Random &rnd) {
    const InputVectorField f = [](const Vars &x, const Vars &u) {
        return Vars{x[0] + 0.1 * x[1], x[1] + 0.1 * sin(x[0]) * x[1] + exp(0.2 * x[0]) * u[0]};
    };
    const InputVectorField g = [](const Vars &x, const Vars &u) {
        return Vars{x[0] * x[0] + cos(x[1]) * u[0]};
    };
    // one input, one output, K time points
    const int64_t n = 2, m = 1, K = 5;
    const double dt = 0.1;
    const NonlinearSysDT sys(f, n, m, dt, g, 1);
    const Tensor x0 = rnd.matrix(1, n) * 0.5, u = rnd.matrix(K, m) * 0.5;
    const auto request = [&](const std::string &op) {
        const Vars x = aux_vars(0, n), v = aux_vars(n, m);
        Json j = aux_request(op);
        j.set("n", n).set("m", m).set("K", K);
        j.set("f", aux_trees(f(x, v), n)).set("g", aux_trees(g(x, v), n));
        j.set("x0", aux_column(x0)).set("u", aux_matrix(u));
        return j;
    };
    // one run with one input per step
    SimulationProblem problem;
    problem.initial_state = x0;
    problem.t_final = double(K - 1) * dt;
    std::vector<Tensor> signal;
    signal.reserve(std::size_t(K));
    for (int64_t k = 0; k < K; ++k) {
        signal.push_back(u.slice(0, k, k + 1).reshape(Shape{m}));
    }
    problem.input_signal = signal;
    problem.with_output = true;
    const Trajectory T = sys.simulate(problem);
    const Json run = cora::lean::call(request("nonlinearSysDT.simulate"));
    aux_check_boxes("nonlinearSysDT x", T.x()->data(), run.at("x"));
    aux_check_boxes("nonlinearSysDT y", T.y()->data(), run.at("y"));

    const GeneralOutputModel G = sys.general_output_model(K, x0.squeeze(0), u);
    const Json reply = cora::lean::call(request("nonlinearSysDT.computeGO"));
    // CORA.cpp's x has one state more, that of K + 1 time points, whose last input no state reads
    Json longer = request("nonlinearSysDT.simulate");
    Numbers rows = u.data();
    rows.resize(std::size_t((K + 1) * m), 0.0);
    longer.set("K", K + 1).set("u", aux_matrix(rows, K + 1, m));
    aux_check_boxes("nonlinearSysDT G.x", G.x->data(), cora::lean::call(longer).at("x"));
    aux_check_boxes("nonlinearSysDT G.x of the model", aux_part(G.x->data(), 0, std::size_t(K * n)),
                    reply.at("x"));
    aux_check_boxes("nonlinearSysDT G.y", G.y->data(), reply.at("y"));
    aux_check_boxes("nonlinearSysDT G.A", G.A.data(), reply.at("A"));
    aux_check_nested("nonlinearSysDT G.B", G.B.data(), reply.at("B"));
    aux_check_boxes("nonlinearSysDT G.C", G.C.data(), reply.at("C"));
    aux_check_nested("nonlinearSysDT G.D", G.D.data(), reply.at("D"));
}

/// The entry [k][j] of a tensor (K, J, r, c), or [k] of (K, r, c).
Numbers aux_entry(const Tensor &T, int64_t k) { return T.slice(0, k, k + 1).data(); }
Numbers aux_entry(const Tensor &T, int64_t k, int64_t j) {
    return T.slice(0, k, k + 1).slice(1, j, j + 1).data();
}

/// The maps of NonlinearARX's model against the oracle's, entry t at the time point p - 1 + t.
void aux_arx_model(const std::string &at, const GeneralOutputModel &G, const Json &reply, int64_t p,
                   int64_t q, int64_t m, int64_t K) {
    const int64_t n = p * q;
    // the given time points: selections of the given outputs, and zeros
    for (int64_t k = 0; k < p; ++k) {
        Numbers C(std::size_t(q * n), 0.0);
        for (int64_t i = 0; i < q; ++i) {
            C[std::size_t(i * n + k * q + i)] = 1.0;
        }
        aux_check("nonlinearARX given C" + at, aux_entry(G.C, k), C);
        aux_check("nonlinearARX given D" + at, aux_entry(G.D, k),
                  Numbers(std::size_t(K * q * m), 0.0));
        aux_check("nonlinearARX given E" + at, aux_entry(*G.E, k),
                  Numbers(std::size_t(K * q * q), 0.0));
    }
    for (int64_t k = 0; k + 1 < p; ++k) {
        aux_check("nonlinearARX early A" + at, aux_entry(G.A, k), Numbers(std::size_t(n * n), 0.0));
    }
    // the later time points: the window, its maps and their last blocks
    for (const std::string end : {"inf", "sup"}) {
        for (int64_t t = 0; t <= K - p; ++t) {
            const int64_t k = p - 1 + t;
            const std::size_t s = std::size_t(t);
            const Numbers W = aux_numbers(reply.at("W")[s].at(end));
            const Numbers A = aux_numbers(reply.at("A")[s].at(end));
            aux_check("nonlinearARX W" + at + " " + end,
                      aux_entry(*G.y, 0).empty()
                          ? Numbers{}
                          : aux_part(G.y->data(), std::size_t((k + 1 - p) * q), std::size_t(n)),
                      W);
            aux_check("nonlinearARX G.A" + at + " " + end, aux_entry(G.A, k), A);
            // the last block of the window is the output at k
            if (t > 0) {
                aux_check("nonlinearARX G.C" + at + " " + end, aux_entry(G.C, k),
                          aux_part(A, std::size_t((n - q) * n), std::size_t(q * n)));
            }
            // the maps of the inputs, D their last block
            for (int64_t j = 0; j < K; ++j) {
                const Numbers B = aux_numbers(reply.at("B")[s][std::size_t(j)].at(end));
                aux_check("nonlinearARX G.B" + at + " " + end, aux_entry(G.B, k, j), B);
                if (t > 0) {
                    aux_check("nonlinearARX G.D" + at + " " + end, aux_entry(G.D, k, j),
                              aux_part(B, std::size_t((n - q) * m), std::size_t(q * m)));
                }
            }
            for (int64_t j = 0; j < K - p; ++j) {
                const Numbers F = aux_numbers(reply.at("F")[s][std::size_t(j)].at(end));
                aux_check("nonlinearARX G.F" + at + " " + end, aux_entry(*G.F, k, p + j), F);
                if (t > 0) {
                    aux_check("nonlinearARX G.E" + at + " " + end, aux_entry(*G.E, k, p + j),
                              aux_part(F, std::size_t((n - q) * q), std::size_t(q * q)));
                }
            }
        }
    }
    // no error enters at a given time point
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t j = 0; j < p; ++j) {
            aux_check("nonlinearARX G.F given" + at, aux_entry(*G.F, k, j),
                      Numbers(std::size_t(n * q), 0.0));
        }
    }
}

void aux_nonlinear_arx(oracle::Random &rnd, int64_t q) {
    const std::string at = " q" + std::to_string(q);
    const InputVectorField f = [q](const Vars &x, const Vars &u) {
        Vars y{0.4 * x[std::size_t(q)] - 0.1 * x[0] * x[0] + sin(u[2]) + 0.3 * u[1] * u[0]};
        if (q == 2) {
            y.push_back(0.3 * x[1] + 0.2 * cos(x[3]) * x[2] + u[2]);
        }
        return y;
    };
    // order 2 with one input
    const int64_t p = 2, m = 1, K = 6, n = p * q;
    const double dt = 0.1;
    const NonlinearARX sys(f, q, m, p, dt);
    const Tensor y0 = rnd.matrix(p, q) * 0.5, u = rnd.matrix(K, m) * 0.5;
    const auto request = [&](const std::string &op) {
        const Vars x = aux_vars(0, n), v = aux_vars(n, (p + 1) * m);
        Json j = aux_request(op);
        j.set("p", p).set("m", m).set("f", aux_trees(f(x, v), n));
        return j;
    };
    const auto run_request = [&](const std::string &op) {
        Json j = request(op);
        j.set("y0", aux_column(y0)).set("u", aux_matrix(u)).set("K", K);
        return j;
    };
    const Trajectory T = sys.simulate(y0, double(K - 1) * dt, u);
    const Json run = cora::lean::call(run_request("nonlinearARX.simulate"));
    aux_check_boxes("nonlinearARX y" + at, T.y()->data(), run.at("y"));
    const GeneralOutputModel G = sys.general_output_model(K, y0, u);
    aux_check("nonlinearARX G.y" + at, G.y->data(), T.y()->data());
    aux_arx_model(at, G, cora::lean::call(run_request("nonlinearARX.computeGO")), p, q, m, K);

    // the converted system: one step of it at a window and the inputs u(k-p) .. u(k)
    const NonlinearSysDT step = sys.nonlinear_sys_dt();
    const Tensor x = rnd.matrix(n, 1) * 0.5, v = rnd.matrix((p + 1) * m, 1) * 0.5;
    Json j = request("nonlinearARX.nonlinearSysDT");
    j.set("x", aux_column(x)).set("u", aux_column(v));
    SimulationProblem problem;
    problem.initial_state = x.reshape(Shape{1, n});
    problem.input = v.reshape(Shape{(p + 1) * m});
    problem.t_final = dt;
    const Numbers next = step.simulate(problem).x()->data();
    aux_check_box("nonlinear_sys_dt" + at, aux_part(next, std::size_t(n), std::size_t(n)),
                  cora::lean::call(j).at("Y"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("linearSysDT.simulate")) {
        return 0;
    }
    oracle::run("outputModels", [](oracle::Random &rnd) {
        aux_isconform();
        for (int rep = 0; rep < 3; ++rep) {
            aux_linear_sys_dt(rnd, 3, 2, true);
            aux_linear_sys_dt(rnd, 2, 0, false);
            aux_linear_arx(rnd, 1, 2, 1);
            aux_linear_arx(rnd, 3, 2, 2);
            aux_linear_nonlinear_sys(rnd, 1);
            aux_linear_nonlinear_sys(rnd, 4);
            aux_nonlinear_sys_dt(rnd);
            aux_nonlinear_arx(rnd, 1);
            aux_nonlinear_arx(rnd, 2);
        }
    });
    return test::finish("lean output models");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
