// test_lean_linear_sys_verify_zonotope_search - the search of verify's zonotope algorithm
//
// Between its proven passes the zonotope algorithm of verify chooses: the first error bound from
// sampled trajectories, the distances of a pass's sets to the specifications, the next error bound
// by them, and the candidates of a violation. An error there costs passes or a verdict, never makes
// a wrong one, so the verdict alone does not show it. Here every choice of a run is CORALean's, bit
// for bit: the first bound (LinearSys.verifyZonotopeInitErrorFloat), per pass the distances and
// what follows (LinearSys.verifyZonotopeRefineFloat), the candidates in their order
// (LinearSys.verifyZonotopeWitnessesFloat). The distances also alone, on sets drawn at random, and
// the values of their linear programs within the bounds that CORALean checks exactly.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_verifyRA_zonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive_sound.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_ra_geometry.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_step.h"
#include "linear_sys_verify_zonotope_testing.h"
#include "oracle_testing.h"
#include "spec_testing.h"
#include "testing.h"
#include "verify_zonotope_cases.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using namespace test::zonotope_verify;
using test::zonotope_cases::Case;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vec = std::vector<double>;


// The wire ----------------------------------------------------------------------------------------

/// A column of the request.
Json aux_column(const Vec &v) {
    return lean::Tensor(Tensor::from_data(v, {int64_t(v.size()), 1})).to_json();
}

/// The specification {safe, A, b}.
Json aux_spec(const VerifySpecSet &S) {
    Vec a;
    for (const Vec &row : S.a) {
        a.insert(a.end(), row.begin(), row.end());
    }
    const auto rows = int64_t(S.b.size()), q = int64_t(S.a.front().size());
    return Json::object()
        .set("safe", Json(S.safe))
        .set("A", lean::Tensor(Tensor::from_data(a, {rows, q})).to_json())
        .set("b", aux_column(S.b));
}
lean::Wire aux_specs(const std::vector<VerifySpecSet> &specs) {
    Json out = Json::array();
    for (const VerifySpecSet &S : specs) {
        out.push(aux_spec(S));
    }
    return {out, ""};
}

/// The output set {c, G, r}.
Json aux_set(const VerifyZono &Z) {
    Json G = Json::array();
    for (const Vec &g : Z.G) {
        G.push(aux_column(g));
    }
    return Json::object().set("c", aux_column(Z.c)).set("G", G).set("r", aux_column(Z.r));
}

/// The steps {start, width, error, set} of a pass.
lean::Wire aux_steps(const std::vector<AdaptiveSoundStep> &steps) {
    Json out = Json::array();
    for (const AdaptiveSoundStep &s : steps) {
        out.push(Json::object()
                     .set("start", Json(s.start))
                     .set("width", Json(s.width))
                     .set("error", lean::Wire(s.error).json)
                     .set("set", s.sets ? aux_set(s.sets->first) : Json()));
    }
    return {out, ""};
}

/// Per specification its stretches of cells.
lean::Wire aux_cells(const std::vector<std::vector<CellStretch>> &cells) {
    Json out = Json::array();
    for (const std::vector<CellStretch> &U : cells) {
        Json stretches = Json::array();
        for (const CellStretch &s : U) {
            stretches.push(Json::array().push(Json(s[0])).push(Json(s[1])));
        }
        out.push(stretches);
    }
    return {out, ""};
}

/// A scalar of a reply: null is NaN, "inf" and "-inf" the infinities.
double aux_scalar(const lean::Reply &r, const char *key) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    if (r.member(key).is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto text = r.get<std::string>(key);
    return text == "inf" ? inf : text == "-inf" ? -inf : lean::Tensor::decode(text);
}

/// A step of a reply, -1 for null.
int64_t aux_index(const lean::Reply &r, const char *key) {
    return r.member(key).is_null() ? -1 : r.get<int64_t>(key);
}

/// A value against the oracle's, where both may be no number.
void aux_check(const std::string &at, double mine, double theirs) {
    if (std::isnan(mine) || std::isnan(theirs) || std::isinf(mine) || std::isinf(theirs)) {
        test::check(mine == theirs || (std::isnan(mine) && std::isnan(theirs)), at);
        return;
    }
    test::oracle::check(at, mine, theirs);
}


// The search --------------------------------------------------------------------------------------

/// The fields of the system: the state matrix, the initial set, the input and the outputs.
std::vector<lean::Operand> aux_system_fields(const Problem &P, bool input) {
    const Lean L = aux_lean(P);
    std::vector<lean::Operand> fields{{"A", lean::Tensor(P.A)},
                                      {"x0", lean::Tensor(L.x0)},
                                      {"G0", lean::Tensor(L.G0)},
                                      {"C", lean::Tensor(P.C)}};
    if (input) {
        fields.push_back({"B", lean::Tensor(P.B)});
        fields.push_back({"uc", lean::Tensor(L.uc)});
        fields.push_back({"GU", lean::Tensor(L.GU)});
    }
    return fields;
}

/// The search of a pass against the oracle's: the distances with their steps and the next error
/// bound. Returns the reply.
lean::Reply aux_refine(const std::string &at, const Problem &P, const VerifyZonotopeSearch &s,
                       const std::vector<std::vector<CellStretch>> &open) {
    const lean::Reply r =
        lean::ask("linearSys.verifyZonotopeRefine", {{"q", P.C.shape()[0]},
                                                     {"specs", aux_specs(P.specs)},
                                                     {"steps", aux_steps(s.steps)},
                                                     {"asked", aux_cells(s.asked)},
                                                     {"open", aux_cells(open)},
                                                     {"error", s.error},
                                                     {"factors", s.factors}});
    const VerifyZonotopeDistances &d = s.distances;
    const auto distance = [&](const char *key, double value, int step) {
        const lean::Reply theirs = r.member(key);
        aux_check(at + " " + key, value, aux_scalar(theirs, "value"));
        test::check(step == aux_index(theirs, "step"), at + " " + key + ": the step");
    };
    distance("go", d.go, d.ind_go);
    distance("gi", d.gi, d.ind_gi);
    distance("fo", d.fo, d.ind_fo);
    distance("fi", d.fi, d.ind_fi);
    // the next error bound; none where a witness is sought or the refinements are spent
    test::check((s.next > 0) == r.has("next"), at + ": refined by both or neither");
    if (s.next > 0 && r.has("next")) {
        aux_check(at + " next", s.next, aux_scalar(r, "next"));
    }
    return r;
}

/// The candidates of the steps the oracle names, in order, against the witnesses verify tried: it
/// tries them one by one until one holds.
void aux_witnesses(const std::string &name, const Problem &P, double t_final,
                   const VerifyZonotopeTrace &trace, const lean::Reply &choice, bool falsified) {
    const lean::Reply w = choice.member("witness");
    const auto spec = std::size_t(w.get<int64_t>("spec"));
    std::vector<lean::Reply> all;
    for (const char *key : {"step", "furthest"}) {
        const int64_t j = aux_index(w, key);
        if (j < 0) {
            continue;
        }
        // the step's times, from its cells
        const AdaptiveSoundStep &s = trace.searches.back().steps[std::size_t(j)];
        const auto time = [&](int64_t cell) { return t_final * std::ldexp(double(cell), -30); };
        std::vector<lean::Operand> fields = aux_system_fields(P, true);
        fields.push_back({"spec", lean::Wire(aux_spec(P.specs[spec]), "")});
        fields.push_back({"t0", time(s.start)});
        fields.push_back({"t1", time(s.start + s.width)});
        fields.push_back({"tFinal", t_final});
        for (const lean::Reply &c :
             lean::ask("linearSys.verifyZonotopeWitnesses", fields).list("witnesses")) {
            all.push_back(c);
        }
    }
    // those tried, in the same order
    const std::vector<VerifyZonoWitness> &tried = trace.witnesses;
    test::check(falsified ? !tried.empty() && tried.size() <= all.size()
                          : tried.size() == all.size(),
                name + ": as many witnesses as candidates, or up to the first that holds");
    for (std::size_t i = 0; i < tried.size() && i < all.size(); ++i) {
        const std::string at = name + " witness " + std::to_string(i);
        test::check(tried[i].spec == spec, at + ": the specification");
        aux_check(at + " t", tried[i].t, aux_scalar(all[i], "t"));
        const auto column = [](const Vec &v) {
            return Tensor::from_data(v, {int64_t(v.size()), 1});
        };
        test::oracle::check(at + " b", column(tried[i].b), all[i].get<lean::Tensor>("b"));
        test::oracle::check(at + " beta", column(tried[i].beta), all[i].get<lean::Tensor>("beta"));
    }
}

/// The search of a run: the first error bound, every refinement and the witnesses.
void aux_search(const std::string &name, const Problem &P, double t_final,
                const VerifyResult &result, const VerifyZonotopeTrace &trace) {
    // 1. the first error bound
    std::vector<lean::Operand> fields = aux_system_fields(P, false);
    fields.push_back({"specs", aux_specs(P.specs)});
    fields.push_back({"tFinal", t_final});
    aux_check(name + ": the first error bound", trace.first_error,
              aux_scalar(lean::ask("linearSys.verifyZonotopeInitError", fields), "error"));
    // 2. pass by pass from it, each search after the flags of its pass
    double error = trace.first_error;
    for (std::size_t i = 0; i < trace.searches.size(); ++i) {
        const std::string at = name + " search " + std::to_string(i);
        const VerifyZonotopeSearch &s = trace.searches[i];
        test::check(s.error == error, at + ": from the error bound before");
        const lean::Reply r = aux_refine(at, P, s, trace.open[i]);
        error = s.next;
        // 3. the witnesses, sought by the last search alone
        const bool last = i + 1 == trace.searches.size();
        test::check(last || !r.has("witness"), at + ": the search ends with a witness");
        test::check(!last || trace.witnesses.empty() || r.has("witness"),
                    at + ": a witness is sought by both or neither");
        if (last && r.has("witness")) {
            aux_witnesses(name, P, t_final, trace, r, result.falsification.has_value());
        }
    }
}

/// The run of verify on the problem and its search against the oracle's.
void aux_run(const std::string &name, const Problem &P, double t_final) {
    std::vector<Specification> specs;
    for (const VerifySpecSet &S : P.specs) {
        std::vector<std::pair<Tensor, double>> rows;
        rows.reserve(S.b.size());
        for (std::size_t r = 0; r < S.b.size(); ++r) {
            rows.emplace_back(Tensor::from_data(S.a[r], {int64_t(S.a[r].size()), 1}), S.b[r]);
        }
        const Polytope H = test::polytope(rows);
        specs.push_back(S.safe ? Specification::safe_set(H) : Specification::unsafe_set(H));
    }
    VerifyZonotopeTrace trace;
    const VerifyResult r =
        priv_verify_ra_zonotope(LinearSys(P.A, P.B, P.C), P.R0, P.U, t_final, specs, &trace);
    aux_search(name, P, t_final, r, trace);
}

/// A case of test::zonotope_cases as a problem.
Problem aux_problem(const Case &k) {
    Problem P{
        Tensor({{-0.3, 2.0}, {-2.0, -0.3}}),
        Tensor({{0.5}, {1.0}}),
        Tensor({{1.0, 0.0}, {0.5, 1.0}}),
        Zonotope(Tensor::from_data(k.c, {2}), Tensor::from_data(k.G, {int64_t(k.G.size()) / 2, 2})),
        Zonotope(Tensor::from_data({k.uc}, {1}), Tensor::from_data({k.gu}, {1, 1})),
        {}};
    for (const test::zonotope_cases::Part &s : k.sets) {
        P.specs.push_back({s.safe, s.a, s.b});
    }
    return P;
}

/// A corner x_1 >= 1.15 + |x_2| just before the initial box: no row separates it, and in three
/// outputs the sound check knows only the rows. The distances find the sets apart, so the bound is
/// refined by a factor until these refinements are spent.
Problem aux_corner_of_three_outputs() {
    Problem P = aux_rotation({});
    P.C = Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.0, 0.0}});
    P.U = Zonotope(Tensor({0.0}), Tensor::zeros({0, 1}));
    VerifySpecSet corner;
    corner.safe = false;
    corner.a = {{-1.0, 1.0, 0.0}, {-1.0, -1.0, 0.0}};
    corner.b = {-1.15, -1.15};
    P.specs = {corner};
    return P;
}

/// An unsafe box that some runs enter from a box longer in its second state.
Problem aux_box_entered() {
    Problem P = aux_rotation({aux_unsafe_box({0.4, -0.9}, {0.9, -0.6})});
    P.R0 = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.02, 0.0}, {0.0, 0.3}}));
    P.U = Zonotope(Tensor({0.0}), Tensor::zeros({0, 1}));
    return P;
}


// The distances -----------------------------------------------------------------------------------

/// The zonotope of the search: the generators, then the box where it has a width.
ZHost aux_host(const VerifyZono &Z) {
    std::vector<Vec> G = Z.G;
    for (std::size_t i = 0; i < Z.r.size(); ++i) {
        if (Z.r[i] != 0) {
            G.emplace_back(Z.r.size(), 0.0);
            G.back()[i] = Z.r[i];
        }
    }
    ZHost H{int(Z.c.size()), int(G.size()), Z.c, {}};
    for (std::size_t i = 0; i < Z.c.size(); ++i) {
        for (const Vec &g : G) {
            H.G.push_back(g[i]);
        }
    }
    return H;
}

/// The distances of one set to one specification, with `certify` also the checked bounds of their
/// programs; the number of programs with a value and with a lower bound of it.
std::array<int, 2> aux_distances(const std::string &at, const VerifyZono &Z, const VerifySpecSet &S,
                                 double rho, bool certify) {
    const lean::Reply r =
        lean::ask("linearSys.verifyZonotopeDistance", {{"q", int64_t(Z.c.size())},
                                                       {"set", lean::Wire(aux_set(Z), "")},
                                                       {"spec", lean::Wire(aux_spec(S), "")},
                                                       {"rho", rho},
                                                       {"certify", certify}});
    // the same set and specification here
    std::vector<SpecRow> rows;
    rows.reserve(S.b.size());
    for (std::size_t i = 0; i < S.b.size(); ++i) {
        rows.push_back({S.a[i], S.b[i]});
    }
    const Poly P = priv_ra_polytope(rows, int64_t(Z.c.size()), 1.0);
    const ZHost H = aux_host(Z);
    // each distance
    aux_check(at + " containment", priv_ra_containment_check_zono(H, P),
              aux_scalar(r, "containment"));
    aux_check(at + " inner excess", priv_ra_containment_check_inner({H, rho}, P),
              aux_scalar(r, "innerExcess"));
    aux_check(at + " inner gap", priv_ra_intersection_check_inner({H, rho}, P),
              aux_scalar(r, "innerGap"));
    test::check(priv_ra_intersection_check_fast(H, P) == r.get<bool>("meets"), at + " meets");
    aux_check(at + " hull length", priv_ra_distance_intersection_zono(H, P),
              aux_scalar(r, "hullLength"));
    // the solver's value within the bounds proved of it; no value only where none is feasible
    int values = 0, proved = 0;
    for (const lean::Reply &p : certify ? r.list("programs") : std::vector<lean::Reply>{}) {
        const std::string of = at + " " + p.get<std::string>("name") + ": ";
        const double value = aux_scalar(p, "value");
        if (std::isnan(value)) {
            test::check(p.get<bool>("empty"), of + "no point, proved");
            continue;
        }
        ++values;
        // a bound that is not proved is none: a point seldom solves the equality rows exactly
        const double lower = aux_scalar(p, "lower"), upper = aux_scalar(p, "upper");
        test::check(!(std::abs(value - lower) > 1e-8) && !(std::abs(upper - value) > 1e-8),
                    of + "the value within its proved bounds");
        proved += std::isnan(lower) ? 0 : 1;
    }
    return {values, proved};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.verifyZonotopeDistance", [](test::oracle::Random &rnd) {
        // sets of two and three outputs near a wedge and a box, eroded and not
        int values = 0, proved = 0;
        for (int trial = 0; trial < 12; ++trial) {
            // the exact check of a program takes seconds: for the small sets, in the first pass
            const bool small = trial < 4, certify = small && test::oracle::pass() == "lean";
            const int64_t q = small ? 2 : 2 + trial % 2, m = small ? 2 : 2 + trial % 4;
            VerifyZono Z{rnd.matrix(q, 1).data(), {}, Vec(std::size_t(q), 0.0)};
            for (int64_t j = 0; j < m; ++j) {
                Z.G.push_back((rnd.matrix(q, 1) * 0.5).data());
            }
            Z.r[std::size_t(trial) % Z.r.size()] = 0.1 * (trial % 3);
            // the two specifications
            VerifySpecSet wedge;
            wedge.a = {rnd.matrix(q, 1).data(), rnd.matrix(q, 1).data()};
            wedge.b = {0.25, 0.5 - 0.1 * trial};
            const Vec lo = (rnd.matrix(q, 1) - 0.25).data();
            Vec hi(lo);
            for (double &v : hi) {
                v += 0.75;
            }
            const std::string at = "set " + std::to_string(trial);
            const double rho = trial % 3 == 0 ? 0.0 : 0.02 * trial;
            for (const auto &[seen, bounded] :
                 {aux_distances(at + " and a wedge", Z, wedge, rho, certify),
                  aux_distances(at + " and a box", Z, aux_unsafe_box(lo, hi), rho, certify)}) {
                values += seen, proved += bounded;
            }
        }
        test::check(test::oracle::pass() != "lean" || (values > 25 && 10 * proved > 9 * values),
                    "nearly every value has a proved bound: " + std::to_string(proved) + " of " +
                        std::to_string(values));
    });
    test::oracle::run("linearSys.verifyZonotopeRefine", [](test::oracle::Random &) {
        // verified and falsified, safe and unsafe sets, one to many passes; the others take minutes
        const std::set<std::string> chosen{"input, four passes", "input, violated after two",
                                           "both, two passes",   "swept 166",
                                           "swept 354",          "swept 50",
                                           "swept 171",          "swept 265"};
        for (const Case &k : test::zonotope_cases::aux_cases()) {
            if (chosen.count(k.name) > 0) {
                aux_run(k.name, aux_problem(k), k.t_final);
            }
        }
        if (test::long_tier()) {
            for (const Case &k : test::zonotope_cases::aux_cases()) {
                aux_run(k.name, aux_problem(k), k.t_final);
            }
        }
        // refined by a factor until that is spent, and an unsafe box entered
        aux_run("a corner of three outputs", aux_corner_of_three_outputs(), 0.05);
        aux_run("a box entered", aux_box_entered(), 0.5);
        // from (0, 1) the first state alone sets the first step of the simulation
        const Case upward{
            "upward",   {{false, {{-1, 0}, {1, 0}, {0, -1}, {0, 1}}, {-1.0, 1.08, -0.86, 1.2}}},
            {0.0, 1.0}, {0.0, 0.0},
            0.2,        0.1,
            2.0};
        aux_run(upward.name, aux_problem(upward), upward.t_final);
    });
    return test::finish("lean linearSys verify zonotope search");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
