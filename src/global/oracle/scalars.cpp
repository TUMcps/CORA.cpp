// scalars - the wire form of doubles for the oracle ops that may send NaN and the infinities
//
// See also: lean/scalars.h, lean/request.h

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the client of the CORALean oracle; CORA has no counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/scalars.h"
#include "cora/global/json.h"
#include "cora/global/oracle/tensor.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace cora::lean {


// ===========================================  MAIN  =========================================== //

Json wire_scalar(double x) {
    // 1. NaN is null
    if (std::isnan(x)) {
        return Json();
    }
    // 2. an infinity is its sign and "inf"
    if (std::isinf(x)) {
        const std::string sign = x > 0 ? "" : "-";
        return Json(sign + "inf");
    }
    // 3. else the exact text
    return Json(Tensor::encode(x));
}

Json wire_scalars(const std::vector<double> &values) {
    Json list = Json::array();
    for (const double x : values) {
        list.push(wire_scalar(x));
    }
    return list;
}

Json wire_rows(const std::vector<std::vector<double>> &rows) {
    Json list = Json::array();
    for (const std::vector<double> &row : rows) {
        list.push(wire_scalars(row));
    }
    return list;
}

double read_scalar(const Json &j) {
    // 1. null is NaN, the two names the infinities, else the exact text
    if (j.is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (j.text.ends_with("inf")) {
        const double infinity = std::numeric_limits<double>::infinity();
        return j.text.starts_with("-") ? -infinity : infinity;
    }
    return Tensor::decode(j.text);
}

std::vector<double> read_scalars(const Json &list) {
    std::vector<double> values;
    values.reserve(list.size());
    for (std::size_t i = 0; i < list.size(); ++i) {
        values.push_back(read_scalar(list[i]));
    }
    return values;
}

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
