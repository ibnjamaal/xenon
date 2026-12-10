// xenon-engine chat surface: OpenAI-compatible /v1/chat/completions built on
// llama-common's chat-template + tool-call machinery (common_chat_session) on
// top of this engine's batch-1 generation core.
//
// Split of responsibilities (mirrors halogen, but rendering lives engine-side so
// the Python front stays a thin lazy-load/router proxy):
//   - llama-common renders the chat template, derives tool grammars/stops, and
//     parses model output back into structured content / reasoning / tool_calls.
//   - this engine generates tokens (its own KV pool / branch / sampler core).
//   - the HTTP layer shapes the OpenAI wire format and streams SSE.
//
// Two entry points share one render path (render_chat):
//   - chat_complete:       non-streaming; generate_sync + one-shot parse.
//   - ChatStream:          streaming; the HTTP layer drives step() per
//                          chunked-provider call, so deltas are parsed and
//                          emitted as they are produced (same shape as the
//                          raw /generate stream).

#include "engine.h"
#include "oa_compat.h"

#include <algorithm>
#include <ctime>

namespace xenon {

namespace {

// llama-common's chat parsers take common_json; the HTTP layer speaks nlohmann.
// Both model the same JSON, so the bridge is a serialize/reparse (the engine
// already uses this bridge for grammar_from_schema).
common_json to_common_json(const json & nj) {
    return common_json::parse(nj.dump());
}

} // namespace

// ---- shared render path ------------------------------------------------------

namespace {

struct ChatRender {
    GenerateRequest req;                            // prompt rendered, stops/grammar merged
    std::unique_ptr<common_chat_session> session;   // owns the output parser state
};

// Validates the request, renders the chat prompt through llama-common and
// folds template-derived stops/grammars into the GenerateRequest. Both
// chat_complete and ChatStream start here; neither may touch engine state
// beyond the (immutable-after-load) template/vocab handles and the public
// grammar converter.
ChatRender render_chat(XenonEngine & engine, common_chat_templates * tmpls,
                       const llama_vocab * vocab, const json & request) {
    if (!tmpls)
        throw EngineError("this model has no chat template; /v1/chat/completions is unavailable for it");
    if (!request.contains("messages") || !request["messages"].is_array())
        throw EngineError("'messages' must be an array");

    GenerateRequest req;
    req.add_special = false;    // the template owns BOS/EOS placement
    req.parse_special = true;   // rendered output carries special-token markers
    std::string err;
    if (!parse_oa_sampling(request, req, err)) throw EngineError(err);

    // ---- structured-output grammar (explicit grammar wins, then response_format) ----
    std::string grammar;
    if (request.contains("grammar") && !request["grammar"].is_null()) {
        if (!request["grammar"].is_string()) throw EngineError("'grammar' must be a string (GBNF)");
        grammar = request["grammar"].get<std::string>();
    } else if (request.contains("response_format") && request["response_format"].is_object()) {
        const json & rf = request["response_format"];
        const std::string rtype = rf.value("type", "");
        if (rtype == "json_schema") {
            json schema = json::object();
            if (rf.contains("json_schema") && rf["json_schema"].is_object()
                && rf["json_schema"].contains("schema")) {
                schema = rf["json_schema"]["schema"];
            }
            grammar = engine.grammar_from_schema(schema);  // throws EngineError on a bad schema
        } else if (rtype == "json_object") {
            grammar = engine.grammar_from_schema(json{{"type", "object"}});
        }
    }

    // ---- render the chat prompt through llama-common ----
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(to_common_json(request["messages"]));
    const json tools_j = request.contains("tools") ? request["tools"] : json::array();
    inputs.tools = common_chat_tools_parse_oaicompat(to_common_json(tools_j));
    const json tool_choice_j = request.contains("tool_choice") ? request["tool_choice"] : json("auto");
    inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(to_common_json(tool_choice_j), inputs.tools);
    inputs.grammar = grammar;
    inputs.add_generation_prompt = request.contains("add_generation_prompt")
                                 ? request["add_generation_prompt"].get<bool>() : true;
    inputs.use_jinja = true;
    inputs.parallel_tool_calls = request.contains("parallel_tool_calls")
                                ? request["parallel_tool_calls"].get<bool>() : false;
    if (request.contains("enable_thinking") && request["enable_thinking"].is_boolean())
        inputs.enable_thinking = request["enable_thinking"].get<bool>();

    common_chat_session_params session_params;
    session_params.echo = request.contains("echo") ? request["echo"].get<bool>() : false;

    ChatRender out;
    out.session = std::make_unique<common_chat_session>(tmpls, vocab, inputs, session_params);

    const std::string prompt = out.session->prompt().str();
    if (prompt.empty()) throw EngineError("chat template rendered an empty prompt");

    // Template-derived stops (e.g. <|im_end|>) and any template grammar are part
    // of correct chat behavior; merge user stops with them.
    for (const auto & s : out.session->additional_stops()) {
        if (std::find(req.stops.begin(), req.stops.end(), s) == req.stops.end()) req.stops.push_back(s);
    }
    const std::string tmpl_grammar = out.session->grammar();
    req.grammar = tmpl_grammar.empty() ? grammar : tmpl_grammar;
    req.prompt = prompt;
    out.req = std::move(req);
    return out;
}

} // namespace

// ---- non-streaming -----------------------------------------------------------

json XenonEngine::chat_complete(const json & request) {
    // No engine lock here: tmpls_/vocab_ are immutable after load, rendering and
    // output parsing touch only local state, and generate_sync() acquires the
    // batch-1 lock itself for the generation. Taking api_mtx_ here would deadlock
    // against generate_begin's own acquire.
    if (!loaded_) throw EngineError("engine not loaded");
    ChatRender rendered = render_chat(*this, tmpls_.get(), vocab_, request);

    // ---- generate ----
    std::string text;
    const GenerateUsage usage = generate_sync(rendered.req, text);

    // ---- parse the model output back into a structured assistant message ----
    common_chat_msg msg = rendered.session->finish(common_chat_input(text));
    std::vector<std::string> tool_ids;
    msg.set_tool_call_ids(tool_ids, [] { return random_id("call_", 24); });

    // ---- shape the OpenAI chat.completion response ----
    json message;
    try {
        message = json::parse(msg.to_json_oaicompat().dump_safe());
    } catch (const std::exception & e) {
        throw EngineError(std::string("failed to serialize assistant message: ") + e.what());
    }

    std::string finish_reason;
    if (!msg.tool_calls.empty())              finish_reason = "tool_calls";
    else if (usage.finish_reason == "length") finish_reason = "length";
    else                                      finish_reason = "stop";

    json response = {
        {"id", random_id("chatcmpl-", 24)},
        {"object", "chat.completion"},
        {"created", static_cast<int64_t>(std::time(nullptr))},
        {"model", cfg_.model_id},
        {"choices", json::array()},
        {"usage", {
            {"prompt_tokens", usage.tokens_evaluated},
            {"completion_tokens", usage.tokens_predicted},
            {"total_tokens", usage.tokens_evaluated + usage.tokens_predicted},
        }},
    };
    response["choices"].push_back({
        {"index", 0},
        {"message", std::move(message)},
        {"finish_reason", finish_reason},
        {"logprobs", nullptr},
    });
    return response;
}

// ---- streaming --------------------------------------------------------------

XenonEngine::ChatStream::ChatStream(XenonEngine & engine, const json & request)
    : engine_(engine) {
    // Render first (no engine lock needed), then take the batch-1 session. A
    // throw here (bad request, busy engine) surfaces to the HTTP layer before
    // any frame is emitted.
    if (!engine_.loaded_) throw EngineError("engine not loaded");
    ChatRender rendered = render_chat(engine_, engine_.tmpls_.get(), engine_.vocab_, request);
    meta_ = {
        {"id", random_id("chatcmpl-", 24)},
        {"object", "chat.completion.chunk"},
        {"created", static_cast<int64_t>(std::time(nullptr))},
        {"model", engine_.config().model_id},
    };
    chat_ = std::move(rendered.session);
    gen_ = engine_.generate_begin(rendered.req);
    gen_started_ = true;
}

XenonEngine::ChatStream::~ChatStream() {
    // Safety net: if the driver dropped the stream without finish(), release the
    // session (and the engine mutex) and log it as a cancellation, not an error.
    if (gen_started_) {
        gen_->cancelled = true;
        engine_.generate_finish(*gen_);
    }
}

void XenonEngine::ChatStream::cancel() {
    if (cancelled_) return;
    cancelled_ = true;
    if (gen_ && !done_) gen_->cancelled = true; // engine logs "cancelled", not "error"
}

bool XenonEngine::ChatStream::step(const std::function<bool(const std::string &)> & on_frame) {
    if (done_ || cancelled_) return false;
    const bool more = engine_.generate_step(*gen_,
        [this, &on_frame](const std::string & delta) { return handle_delta(delta, on_frame); });
    // false = generation over: natural end, stop sequence, length cap, or
    // cancellation (the engine returns false in all of those cases).
    if (!more) done_ = true;
    return more;
}

bool XenonEngine::ChatStream::handle_delta(const std::string & delta,
                                            const std::function<bool(const std::string &)> & on_frame) {
    if (cancelled_) return false;
    // feed() accumulates the parser's view of the assistant message; the diff
    // against the previous view is exactly what may be streamed now.
    common_chat_msg new_msg = chat_->feed(common_chat_input(delta));
    // Stable ids per tool-call slot (the parser may emit none; generate one).
    new_msg.set_tool_call_ids(tool_ids_, [] { return random_id("call_", 24); });
    const std::vector<common_chat_msg_diff> diffs =
        common_chat_msg_diff::compute_diffs(prev_msg_, new_msg);
    prev_msg_ = std::move(new_msg);
    if (diffs.empty()) return true;  // parser holdback (partial markup / stop prefix)
    if (!role_sent_) emit_role_header(on_frame);
    if (cancelled_) return false;
    emit_diff_frames(diffs, on_frame);
    return !cancelled_;
}

void XenonEngine::ChatStream::emit_role_header(const std::function<bool(const std::string &)> & on_frame) {
    if (role_sent_ || cancelled_) return;
    role_sent_ = true;
    json frame = meta_;
    frame["choices"] = json::array({ {
        {"index", 0},
        {"delta", {{"role", "assistant"}}},
        {"finish_reason", nullptr},
    } });
    if (!on_frame(sse_frame(frame))) cancelled_ = true;
}

void XenonEngine::ChatStream::emit_diff_frames(const std::vector<common_chat_msg_diff> & diffs,
                                                const std::function<bool(const std::string &)> & on_frame) {
    for (const auto & d : diffs) {
        if (cancelled_) return;
        json delta = json::object();
        if (!d.reasoning_content_delta.empty()) delta["reasoning_content"] = d.reasoning_content_delta;
        if (!d.content_delta.empty())           delta["content"] = d.content_delta;
        if (d.tool_call_index != std::string::npos) {
            // First sighting carries id+name; later diffs carry argument fragments
            // only (compute_diffs guarantees that split).
            json tc = {{"index", d.tool_call_index}, {"type", "function"}};
            if (!d.tool_call_delta.id.empty())   tc["id"] = d.tool_call_delta.id;
            json fn = json::object();
            if (!d.tool_call_delta.name.empty())      fn["name"] = d.tool_call_delta.name;
            if (!d.tool_call_delta.arguments.empty()) fn["arguments"] = d.tool_call_delta.arguments;
            tc["function"] = std::move(fn);
            delta["tool_calls"] = json::array({std::move(tc)});
        }
        if (delta.empty()) continue;
        json frame = meta_;
        frame["choices"] = json::array({ {
            {"index", 0},
            {"delta", std::move(delta)},
            {"finish_reason", nullptr},
        } });
        if (!on_frame(sse_frame(frame))) { cancelled_ = true; return; }
    }
}

void XenonEngine::ChatStream::finish(const std::function<bool(const std::string &)> & on_frame) {
    if (!gen_started_) return;  // idempotent
    gen_started_ = false;
    const bool engine_cancelled = gen_ && gen_->usage.finish_reason == "cancelled";
    if (cancelled_ || engine_cancelled) {
        engine_.generate_finish(*gen_);
        gen_.reset();
        return;
    }
    // Flush parser state (pending tool markup, stop holdback) and emit whatever
    // tail the parser still owes the client.
    common_chat_msg tail = chat_->finish();
    tail.set_tool_call_ids(tool_ids_, [] { return random_id("call_", 24); });
    const std::vector<common_chat_msg_diff> diffs =
        common_chat_msg_diff::compute_diffs(prev_msg_, tail);
    prev_msg_ = std::move(tail);
    if (!diffs.empty()) {
        if (!role_sent_) emit_role_header(on_frame);
        if (!cancelled_) emit_diff_frames(diffs, on_frame);
    }
    if (!cancelled_) {
        const GenerateUsage u = gen_->usage;
        std::string finish_reason;
        if (!prev_msg_.tool_calls.empty())   finish_reason = "tool_calls";
        else if (u.finish_reason == "length") finish_reason = "length";
        else                                 finish_reason = "stop";
        json frame = meta_;
        frame["choices"] = json::array({ {
            {"index", 0},
            {"delta", json::object()},
            {"finish_reason", finish_reason},
        } });
        frame["usage"] = {
            {"prompt_tokens", u.tokens_evaluated},
            {"completion_tokens", u.tokens_predicted},
            {"total_tokens", u.tokens_evaluated + u.tokens_predicted},
        };
        if (!on_frame(sse_frame(frame))) cancelled_ = true;
        if (!cancelled_) on_frame("data: [DONE]\n\n");
    }
    engine_.generate_finish(*gen_);
    gen_.reset();
}

} // namespace xenon