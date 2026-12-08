// test_replay_buffer_save_torch - writing a buffer into an archive
//
// With its rows a buffer is read back as it was (the same rows, position and samples), without
// them it is read back empty; the rows of a bigger buffer do not fit a smaller one.

// Authors:       Claude Opus 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the buffer's part of Agent::save; CORA saves an agent with MATLAB's save

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/rl/replay_buffer.h"
#include "nn/rl/rl_testing.h"
#include "testing.h"

#include <sstream>

using namespace cora;
using namespace cora::nn;
using namespace cora::nn::rl;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The archive that `buffer` writes, read back.
torch::serialize::InputArchive aux_round_trip(const ReplayBuffer &buffer, bool contents) {
    torch::serialize::OutputArchive out;
    buffer.save(out, contents);
    std::ostringstream os;
    out.save_to(os);
    std::istringstream is(os.str());
    torch::serialize::InputArchive in;
    in.load_from(is);
    return in;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    const BackendScope backend_scope("torch");
    ReplayBuffer buffer(8, 2, 1, 0, rl_test::cpu64(), 7);
    buffer.add(rl_test::transitions(5, 2, 1));
    ReplayBuffer copy(8, 2, 1, 0, rl_test::cpu64(), 1), empty(8, 2, 1, 0, rl_test::cpu64(), 1);
    torch::serialize::InputArchive with_rows = aux_round_trip(buffer, true);
    copy.load(with_rows);
    // the rows, the position and the generator
    check(copy.size() == 5 && copy.position() == 5 &&
              torch::equal(copy.sample(6).state, buffer.sample(6).state),
          "with its rows the buffer is read back as it was");
    torch::serialize::InputArchive without = aux_round_trip(buffer, false);
    empty.load(without);
    check(empty.size() == 0, "without its rows the buffer is read back empty");
    ReplayBuffer small(2, 2, 1, 0, rl_test::cpu64(), 1);
    torch::serialize::InputArchive too_many = aux_round_trip(buffer, true);
    check(raises([&] { small.load(too_many); }, Error::wrong_value),
          "the rows of a bigger buffer do not fit a smaller one");
    {
        ChecksScope off(false);
        torch::serialize::InputArchive again = aux_round_trip(buffer, true);
        copy.load(again);
        check(copy.size() == 5, "a round trip with the checks off");
    }
    return test::failures == 0 ? 0 : 1;
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
