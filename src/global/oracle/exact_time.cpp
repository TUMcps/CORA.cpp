// exact_time - lean::exact_time, the exact time of CORALean (`global.exactTime`)
//
// See also: lean/exact_time.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/exact_time.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::lean {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A list of doubles on the wire, each as its exact text.
Json aux_list(const std::vector<double> &values) {
    Json list = Json::array();
    for (const double x : values) {
        list.push(Json(Tensor::encode(x)));
    }
    return list;
}

} // namespace


// ===========================================  MAIN  =========================================== //

ExactTimeAnswer exact_time(const std::vector<double> &a, const std::vector<double> &b, int64_t k) {
    // 1. the request: both lists and the multiplier
    const Reply r = ask("global.exactTime",
                        {{"a", Wire(aux_list(a), "")}, {"b", Wire(aux_list(b), "")}, {"k", k}});
    // 2. the reply
    ExactTimeAnswer out;
    out.sum = r.get<std::string>("sum");
    out.diff = r.get<std::string>("diff");
    out.times = r.get<std::string>("times");
    out.lt = r.get<bool>("lt");
    out.le = r.get<bool>("le");
    out.nearest = r.get<double>("nearest");
    out.diff_nearest = r.get<double>("diffNearest");
    out.rat_up = r.get<double>("ratUp");
    out.diff_rat_up = r.get<double>("diffRatUp");
    return out;
}

std::vector<std::pair<std::string, std::string>>
time_setdiff(const std::vector<std::pair<double, double>> &U, double t0, double t1) {
    // 1. the pairs as lists of two
    Json pairs = Json::array();
    for (const auto &[a, b] : U) {
        pairs.push(aux_list({a, b}));
    }
    // 2. what remains of them
    const Reply r = ask("global.timeSetdiff", {{"U", Wire(std::move(pairs), "")},
                                               {"t0", Wire(Json(Tensor::encode(t0)), "")},
                                               {"t1", Wire(Json(Tensor::encode(t1)), "")}});
    // 3. the pairs of the reply
    std::vector<std::pair<std::string, std::string>> out;
    for (const Json &iv : r.get<Json>("U").items) {
        out.emplace_back(iv[std::size_t(0)].text, iv[std::size_t(1)].text);
    }
    return out;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
