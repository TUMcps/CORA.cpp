// polytope_programs - the linear programs over a polytope in CORALean (`polytope.*Programs`)
//
// See also: lean/polytope_programs.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/polytope_programs.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The polytope on the wire.
Json aux_polytope(const HalfspaceData &P) {
    Json j = Json::object();
    j.set("n", Json(P.n));
    j.set("A", wire_rows(P.A)).set("b", wire_scalars(P.b));
    j.set("Ae", wire_rows(P.Ae)).set("be", wire_scalars(P.be));
    return j;
}

/// A support of the reply.
SupportAnswer aux_support(const Json &j) {
    SupportAnswer s;
    s.status = j.at("status").text;
    s.value = read_scalar(j.at("value"));
    s.x = read_scalars(j.at("x"));
    return s;
}

/// A list of doubles of the reply that is null for none.
std::optional<std::vector<double>> aux_optional_list(const Json &j) {
    if (j.is_null()) {
        return std::nullopt;
    }
    return read_scalars(j);
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolytopePrograms polytope_programs(const HalfspaceData &P,
                                   const std::vector<std::vector<double>> &directions) {
    // 1. the polytope and the directions
    const Reply r = ask("polytope.programs", {{"P", Wire(aux_polytope(P), "")},
                                              {"directions", Wire(wire_rows(directions), "")}});
    // 2. the answers
    PolytopePrograms out;
    const Json supports = r.get<Json>("supports");
    for (std::size_t i = 0; i < supports.size(); ++i) {
        out.supports.push_back(
            {aux_support(supports[i].at("upper")), aux_support(supports[i].at("lower"))});
    }
    const Json empty = r.get<Json>("isEmpty"), bounded = r.get<Json>("isBounded");
    if (!empty.is_null()) {
        out.is_empty = empty.boolean;
    }
    if (!bounded.is_null()) {
        out.is_bounded = bounded.boolean;
    }
    const Json box = r.get<Json>("boxBounds");
    if (!box.is_null()) {
        out.box = std::pair{read_scalars(box.at("lower")), read_scalars(box.at("upper"))};
    }
    out.chebyshev = aux_optional_list(r.get<Json>("chebyshev"));
    return out;
}

HullPrograms hull_programs(const std::vector<std::vector<double>> &points,
                           const std::vector<std::vector<double>> &queries) {
    // 1. the cloud and the queries
    const Reply r = ask("polytope.hullPrograms", {{"points", Wire(wire_rows(points), "")},
                                                  {"queries", Wire(wire_rows(queries), "")}});
    // 2. the answers
    HullPrograms out;
    out.in_hull = r.get<std::vector<bool>>("inHull");
    out.extreme = r.get<std::vector<int64_t>>("extreme");
    return out;
}

BoxPrograms box_programs(const HalfspaceData &P, const std::vector<double> &lb,
                         const std::vector<double> &ub,
                         const std::vector<std::vector<double>> &costs) {
    // 1. the polytope, the box and the costs
    const Reply r = ask("polytope.boxPrograms", {{"P", Wire(aux_polytope(P), "")},
                                                 {"lb", Wire(wire_scalars(lb), "")},
                                                 {"ub", Wire(wire_scalars(ub), "")},
                                                 {"costs", Wire(wire_rows(costs), "")}});
    // 2. the answers
    BoxPrograms out;
    out.empty = r.get<bool>("empty");
    const Json ranges = r.get<Json>("ranges"), maxima = r.get<Json>("maxima");
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        if (ranges[i].is_null()) {
            out.ranges.emplace_back(std::nullopt);
        } else {
            out.ranges.emplace_back(
                std::pair{read_scalar(ranges[i][0]), read_scalar(ranges[i][1])});
        }
    }
    for (std::size_t i = 0; i < maxima.size(); ++i) {
        if (maxima[i].is_null()) {
            out.maxima.emplace_back(std::nullopt);
        } else {
            out.maxima.emplace_back(
                std::pair{read_scalar(maxima[i].at("value")), read_scalars(maxima[i].at("x"))});
        }
    }
    const Json bounds = r.get<Json>("bounds");
    out.bounds = {read_scalars(bounds.at("lower")), read_scalars(bounds.at("upper"))};
    out.chebyshev = aux_optional_list(r.get<Json>("chebyshev"));
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
