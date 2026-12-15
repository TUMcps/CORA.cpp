// prob_zonotope - lean::ProbZonotope: each op sends the set `{"Z", "cov"}` and reads the answer
//
// The covariance goes as a point interval matrix, a result's as the interval matrix of the reply.
//
// Syntax:
//           see cora/global/oracle/prob_zonotope.h
//
// See also: lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle's `probZonotope.*` ops

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/prob_zonotope.h"
#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The steps of the oracle's square root (and of `max`'s square root and acos), and of the
/// exponential in `max`: more steps of the exponential overflow the range of a double.
constexpr int kNewtonSteps = 100, kMaxSteps = 53, kExpSteps = 30;

/// The set as an operand.
Wire aux_wire(const ProbZonotope &P) { return {P.to_json(), dtype()}; }

} // namespace


// ===========================================  MAIN  =========================================== //

// The set -------------------------------------------------------------------------------------

// the covariance of CORA.cpp is a point: both bounds are its entries
ProbZonotope::ProbZonotope(const cora::sets::ProbZonotope &P)
    : Z_(P.mean()), cov_(Interval(Tensor(P.sigma()), Tensor(P.sigma()))) {}

ProbZonotope::ProbZonotope(Zonotope Z, Interval cov) : Z_(std::move(Z)), cov_(std::move(cov)) {}

ProbZonotope ProbZonotope::from_generators(const Zonotope &Z, const Tensor &g) {
    return from_reply(ask("probZonotope.probZonotope", {{"Z", Z}, {"g", g}}));
}

ProbZonotope ProbZonotope::from_reply(const Reply &reply) {
    return {reply.get<Zonotope>("Z"), reply.get<Interval>("cov")};
}

Json ProbZonotope::to_json() const {
    Json j = Json::object();
    j.set("Z", Z_.to_json()).set("cov", cov_.to_json());
    return j;
}


// As CORA.cpp's ------------------------------------------------------------------------------

ProbZonotope ProbZonotope::plus(const ProbZonotope &P2) const {
    return from_reply(ask("probZonotope.plus", {{"P", aux_wire(*this)}, {"P2", aux_wire(P2)}}));
}

ProbZonotope ProbZonotope::linear_map(const Tensor &M) const {
    return from_reply(ask("probZonotope.mtimes", {{"P", aux_wire(*this)}, {"M", M}}));
}

ProbZonotope ProbZonotope::abs() const {
    return from_reply(ask("probZonotope.abs", {{"P", aux_wire(*this)}}));
}

ProbZonotope ProbZonotope::project(const std::vector<int64_t> &dims) const {
    return from_reply(ask("probZonotope.project", {{"P", aux_wire(*this)}, {"dims", dims}}));
}

ProbZonotope ProbZonotope::reduce(int order) const {
    return from_reply(ask("probZonotope.reduce", {{"P", aux_wire(*this)}, {"order", order}}));
}

Zonotope ProbZonotope::read_mean() const {
    return ask("probZonotope.mean", {{"P", aux_wire(*this)}}).get<Zonotope>("Z");
}

Interval ProbZonotope::read_sigma() const {
    return ask("probZonotope.sigma", {{"P", aux_wire(*this)}}).get<Interval>("cov");
}

bool ProbZonotope::represents_empty_set() const {
    return ask("probZonotope.representsa",
               {{"P", aux_wire(*this)}, {"type", "emptySet"}, {"tol", number(0)}})
        .get<bool>("value");
}


// Outer bounds -------------------------------------------------------------------------------

Zonotope ProbZonotope::zonotope(double m) const {
    return ask("probZonotope.zonotope", {{"P", aux_wire(*this)}, {"m", m}, {"p", kNewtonSteps}})
        .get<Zonotope>("Z");
}

Interval ProbZonotope::interval(double m) const {
    return ask("probZonotope.interval", {{"P", aux_wire(*this)}, {"m", m}, {"p", kNewtonSteps}})
        .get<Interval>("I");
}

double ProbZonotope::sup_norm(double m) const {
    return ask("probZonotope.sup", {{"P", aux_wire(*this)}, {"m", m}, {"p", kNewtonSteps}})
        .get<double>("value");
}

std::optional<double> ProbZonotope::max_density(double m) const {
    const Reply r = ask("probZonotope.max",
                        {{"P", aux_wire(*this)}, {"m", m}, {"p", kMaxSteps}, {"k", kExpSteps}});
    try {
        return r.get<std::optional<double>>("value");
    } catch (const Error &error) {
        // a bound beyond the range of a double (a Gershgorin bound that is barely positive)
        if (error.id() == Error::out_of_domain) {
            return std::nullopt;
        }
        CORA_FAIL(error.id(), error.message());
    }
}

Vertices ProbZonotope::vertices() const {
    const Reply r = ask("probZonotope.vertices", {{"P", aux_wire(*this)}});
    return {r.get<Tensor>("V"), r.get<Interval>("E")};
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
