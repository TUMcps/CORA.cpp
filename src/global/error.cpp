// error - the identifiers of cora::Error and cora::Warning, the one raise, and the warning hook
//
// Syntax:
//           detail::raise(Error::wrong_value, "...", std::source_location::current());
//           warn(Warning::deprecated, "...");
//
// See also: cora/global/error.h, global/call_name.h, cora/global/terminal.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA.cpp only: MATLAB's error and warning identifiers are raised through this hook.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/message.h"
#include "cora/global/terminal.h"
#include "global/call_name.h"
#include "global/help_text.h"
#include "global/stack_frames.h"

#include <memory>
#include <mutex>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The identifier string, the C++ name and the meaning of every Error::Id and Warning::Id, in
/// the order of the enums.
struct Names {
    const char *identifier, *name, *meaning;
};
constexpr Names kNames[Error::count] = {
#define CORA_ERROR(name, identifier, meaning) {identifier, #name, meaning},
#include "cora/global/errors.def"
#undef CORA_ERROR
};
constexpr Names kWarnings[Warning::count] = {
#define CORA_WARNING(name, identifier, meaning) {identifier, #name, meaning},
#include "cora/global/warnings.def"
#undef CORA_WARNING
};

/// The handler of warnings and the lock that guards replacing it.
std::mutex &aux_warning_mutex() {
    static std::mutex mutex;
    return mutex;
}

WarningHandler &aux_warning_handler() {
    static WarningHandler handler = [](const Message &warning) {
        terminal::write(terminal::Stream::err, terminal::format(warning, terminal::Stream::err));
    };
    return handler;
}

/// The record of a message of `kind` and `id` raised at `where`, with the names of the call and,
/// if help has a page of the call, the arguments of help: the call and the `topic` in it.
Message aux_record(MessageKind kind, const char *identifier, const std::string &message,
                   const std::source_location &where, const std::vector<std::string> &topic = {}) {
    const detail::CallNames names = detail::call_names(where);
    std::vector<std::string> help;
    if (detail::has_page(names.call)) {
        help.push_back(names.call);
        help.insert(help.end(), topic.begin(), topic.end());
    }
    return {kind, std::string(identifier).substr(5), names.call, names.inner_call, message, help};
}

/// The record with its kind and id set from the error's identifier.
Message aux_of_error(Error::Id id, Message record) {
    record.kind = MessageKind::error;
    record.id = std::string(Error::identifier(id)).substr(5);
    return record;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Error::Error(Id id, const std::string &message) : Error(id, Message{{}, {}, {}, {}, message, {}}) {
    // the record of a message that names no call
}

Error::Error(Id id, Message record, const std::string &place)
    : std::runtime_error(
          terminal::render(aux_of_error(id, record), terminal::Style{0, true, false})),
      id_(id), record_(std::make_shared<const Message>(aux_of_error(id, std::move(record)))),
      line_(std::make_shared<const std::string>(record_->line())),
      place_(std::make_shared<const std::string>(place)),
      frames_(std::make_shared<const std::vector<void *>>(detail::capture_frames())) {
    // what() is the block without colour, message() the line; the stack is kept as raw addresses
}

const char *Error::identifier(Id id) noexcept { return kNames[id].identifier; }

const char *Error::name(Id id) noexcept { return kNames[id].name; }

const char *Error::meaning(Id id) noexcept { return kNames[id].meaning; }

const char *Warning::identifier(Id id) noexcept { return kWarnings[id].identifier; }

const char *Warning::name(Id id) noexcept { return kWarnings[id].name; }

const char *Warning::meaning(Id id) noexcept { return kWarnings[id].meaning; }

namespace detail {

void raise(Error::Id id, const std::string &message, const std::source_location &where,
           const std::vector<std::string> &topic) {
    // 1. the error, with the names of the call and its help in its record
    throw Error(id, aux_record(MessageKind::error, Error::identifier(id), message, where, topic),
                active_call_place());
}

} // namespace detail

WarningHandler set_warning_handler(WarningHandler handler) {
    // 1. handlers are set one at a time
    std::lock_guard<std::mutex> lock(aux_warning_mutex());
    // 2. the handler so far
    WarningHandler previous = std::move(aux_warning_handler());
    // 3. the new handler
    aux_warning_handler() = std::move(handler);
    // 4. result
    return previous;
}

void warn(Warning::Id id, const std::string &message, const std::source_location &where) {
    // 1. the handler
    WarningHandler handler;
    // 2. a copy of it, taken under the lock, so that it can be replaced meanwhile
    {
        std::lock_guard<std::mutex> lock(aux_warning_mutex());
        handler = aux_warning_handler();
    }
    // 3. the handler reports, if there is one
    if (handler) {
        handler(aux_record(MessageKind::warning, Warning::identifier(id), message, where));
    }
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
