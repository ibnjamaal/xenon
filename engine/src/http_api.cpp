// xenon-engine HTTP API implementation (cpp-httplib).

#include "http_api.h"
#include "oa_compat.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace xenon {

using json = nlohmann::json;

namespace {

json error_body(const std::string & message, const std::string & type,
                const std::string & code) {
    return {{"error", {{"message", message}, {"type", type}, {"code", code}}}};
}

// --- request parsing ---------------------------------------------------------

bool parse_generate_request(const json & body, GenerateRequest & out, std::string & err) {
    try {
        if (body.contains("prompt") && body["prompt"].is_string()) out.prompt = body["prompt"];
        if (body.contains("tokens") && body["tokens"].is_array()) {
            out.tokens.clear();
            for (const auto & t : body["tokens"]) {
                if (!t.is_number_integer()) { err = "'tokens' must be a list of integers"; return false; }
                out.tokens.push_back(static_cast<llama_token>(t.get<int32_t>()));
            }
        }
        if (body.contains("add_special")) out.add_special = body["add_special"].get<bool>();
        if (body.contains("parse_special")) out.parse_special = body["parse_special"].get<bool>();
        if (body.contains("n_predict")) {
            if (!body["n_predict"].is_number_integer()) { err = "'n_predict' must be an integer"; return false; }
            out.n_predict = body["n_predict"].get<int32_t>();
        }
        auto num = [&out, &body](const char * key, float & dst) {
            if (body.contains(key) && !body[key].is_null()) {
                if (!body[key].is_number()) { dst = 0; return false; }
                dst = body[key].get<float>();
            }
            return true;
        };
        if (!num("temperature", out.temperature)) { err = "'temperature' must be a number"; return false; }
        if (!num("top_p", out.top_p)) { err = "'top_p' must be a number"; return false; }
        if (!num("min_p", out.min_p)) { err = "'min_p' must be a number"; return false; }
        if (!num("repeat_penalty", out.repeat_penalty)) { err = "'repeat_penalty' must be a number"; return false; }
        if (!num("frequency_penalty", out.frequency_penalty)) { err = "'frequency_penalty' must be a number"; return false; }
        if (!num("presence_penalty", out.presence_penalty)) { err = "'presence_penalty' must be a number"; return false; }
        if (!num("dry_multiplier", out.dry_multiplier)) { err = "'dry_multiplier' must be a number"; return false; }
        if (body.contains("top_k") && !body["top_k"].is_null()) {
            if (!body["top_k"].is_number_integer()) { err = "'top_k' must be an integer"; return false; }
            out.top_k = body["top_k"].get<int32_t>();
        }
        if (body.contains("seed") && !body["seed"].is_null()) {
            if (!body["seed"].is_number_integer()) { err = "'seed' must be an integer"; return false; }
            out.has_seed = true;
            out.seed = static_cast<uint32_t>(body["seed"].get<int64_t>());
        }
        if (body.contains("stop") && !body["stop"].is_null()) {
            out.stops.clear();
            if (body["stop"].is_string()) out.stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto & s : body["stop"]) {
                    if (!s.is_string()) { err = "'stop' entries must be strings"; return false; }
                    out.stops.push_back(s.get<std::string>());
                }
            } else { err = "'stop' must be a string or list of strings"; return false; }
        }
        if (body.contains("grammar") && !body["grammar"].is_null()) {
            if (!body["grammar"].is_string()) { err = "'grammar' must be a string (GBNF)"; return false; }
            out.grammar = body["grammar"].get<std::string>();
        }
        if (body.contains("branch") && !body["branch"].is_null()) {
            if (!body["branch"].is_string()) { err = "'branch' must be a string"; return false; }
            out.branch = body["branch"].get<std::string>();
        }
        if (body.contains("branch_pin")) out.branch_pin = body["branch_pin"].get<bool>();
    } catch (const std::exception & e) {
        err = std::string("malformed request: ") + e.what();
        return false;
    }
    return true;
}


// Per-streaming-request state shared between the handler and the content provider.
struct StreamCtx {
    GenerateRequest req;
    std::unique_ptr<GenSession> session;
    std::deque<std::string> events;
    bool started = false;
    bool finished = false;
    bool cancelled = false;
};

// Per-request state for streaming /v1/chat/completions (same shape as StreamCtx;
// the ChatStream owns render + parser + session and emits ready-made SSE frames).
struct ChatStreamCtx {
    json body;                                        // raw OpenAI request body
    std::unique_ptr<XenonEngine::ChatStream> stream; // built on the first provider call
    std::deque<std::string> events;
    bool started = false;
    bool finished = false;
    bool cancelled = false;
};

} // namespace

bool run_http_server(XenonEngine & engine, const std::string & host, int port,
                     std::atomic<bool> & stop_flag, bool verbose) {
    httplib::Server svr;
    svr.set_payload_max_length(512 * 1024 * 1024); // long prompts
    svr.set_keep_alive_max_count(0);               // unlimited
    if (verbose) {
        svr.set_logger([](const httplib::Request & req, const httplib::Response & res) {
            std::fprintf(stderr, "[xenon-engine] %s %s -> %d\n",
                         req.method.c_str(), req.path.c_str(), res.status);
        });
    }

    auto json_reply = [](httplib::Response & res, int status, const json & body) {
        res.status = static_cast<int>(status);
        res.set_content(body.dump(), "application/json");
    };
    auto engine_error_reply = [&](httplib::Response & res, const std::exception_ptr & p) {
        try {
            std::rethrow_exception(p);
        } catch (const EngineBusy & e) {
            json_reply(res, 503, error_body(e.what(), "server_error", "engine_busy"));
        } catch (const EngineError & e) {
            json_reply(res, 500, error_body(e.what(), "server_error", "engine_error"));
        } catch (const std::exception & e) {
            json_reply(res, 500, error_body(e.what(), "server_error", "internal"));
        }
    };

    // ---- introspection ----
    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        try {
            json_reply(res, 200, engine.health());
        } catch (const std::exception & e) {
            json_reply(res, 500, error_body(e.what(), "server_error", "internal"));
        }
    });
    svr.Get("/props", [&](const httplib::Request &, httplib::Response & res) {
        try {
            json_reply(res, 200, engine.props());
        } catch (const std::exception & e) {
            json_reply(res, 500, error_body(e.what(), "server_error", "internal"));
        }
    });
    svr.Get("/metrics", [&](const httplib::Request &, httplib::Response & res) {
        json_reply(res, 200, engine.metrics_json());
    });

    // ---- generation ----
    svr.Post("/generate", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        GenerateRequest gen;
        std::string err;
        if (!parse_generate_request(body, gen, err)) {
            json_reply(res, 400, error_body(err, "invalid_request_error", "bad_request"));
            return;
        }
        const bool stream = body.contains("stream") && body["stream"].is_boolean()
                          && body["stream"].get<bool>();

        if (!stream) {
            // synchronous: full generation, one JSON body out
            std::string text;
            try {
                const GenerateUsage usage = engine.generate_sync(gen, text);
                json out = {{"text", std::move(text)},
                            {"model", engine.config().model_id},
                            {"finish_reason", usage.finish_reason},
                            {"usage", {{"prompt_tokens", usage.tokens_evaluated},
                                       {"completion_tokens", usage.tokens_predicted},
                                       {"total_tokens", usage.tokens_evaluated + usage.tokens_predicted},
                                       {"prefill_s", usage.prefill_s},
                                       {"decode_s", usage.decode_s},
                                       {"prefill_t_s", usage.prefill_t_s},
                                       {"decode_t_s", usage.decode_t_s}}}};
                json_reply(res, 200, std::move(out));
            } catch (...) {
                engine_error_reply(res, std::current_exception());
            }
            return;
        }

        // streaming: SSE via a chunked content provider; the session is stepped
        // one unit per provider call so deltas flow as they are produced and a
        // dead socket cancels generation.
        auto ctx = std::make_shared<StreamCtx>();
        ctx->req = std::move(gen);
        res.set_chunked_content_provider(
            "text/event-stream",
            [engine_ref = &engine, ctx](size_t, httplib::DataSink & sink) -> bool {
                try {
                    if (!ctx->started) {
                        ctx->started = true;
                        ctx->session = engine_ref->generate_begin(ctx->req);
                    }
                    if (!ctx->finished && ctx->session) {
                        if (!sink.is_writable()) {
                            ctx->cancelled = true;
                            ctx->session->cancelled = true; // tell the engine so it logs "cancelled", not "error"
                        }
                        if (!ctx->cancelled) {
                            bool more = engine_ref->generate_step(*ctx->session,
                                [ctx](const std::string & delta) {
                                    ctx->events.push_back(sse_frame({{"text", delta}}));
                                    return true; // cancellation is checked between steps via is_writable
                                });
                            if (!more) {
                                const GenerateUsage u = ctx->session->usage;
                                json done_event = {
                                    {"done", true},
                                    {"finish_reason", u.finish_reason},
                                    {"usage", {
                                        {"prompt_tokens", u.tokens_evaluated},
                                        {"completion_tokens", u.tokens_predicted},
                                        {"total_tokens", u.tokens_evaluated + u.tokens_predicted},
                                        {"prefill_s", u.prefill_s},
                                        {"decode_s", u.decode_s},
                                        {"prefill_t_s", u.prefill_t_s},
                                        {"decode_t_s", u.decode_t_s},
                                    }},
                                };
                                ctx->events.push_back(sse_frame(done_event));
                                ctx->finished = true;
                                engine_ref->generate_finish(*ctx->session);
                            }
                        } else {
                            engine_ref->generate_finish(*ctx->session);
                            ctx->finished = true;
                        }
                    }
                    // flush whatever we have
                    while (!ctx->events.empty()) {
                        if (!sink.is_writable()
                            || !sink.write(ctx->events.front().data(), ctx->events.front().size())) {
                            ctx->cancelled = true;
                            if (ctx->session) ctx->session->cancelled = true; // clean cancellation, not error
                            ctx->events.clear();
                            if (!ctx->finished && ctx->session) {
                                engine_ref->generate_finish(*ctx->session);
                                ctx->finished = true;
                            }
                            return false;
                        }
                        ctx->events.pop_front();
                    }
                    if (ctx->finished) {
                        // Clean chunked end: in this httplib fork a provider
                        // returning false means Canceled (connection drops with
                        // no chunked terminator and the completion callback sees
                        // success=false). done() emits the terminator and ends
                        // the provider loop; return true so the response
                        // completes normally.
                        sink.done();
                        return true;
                    }
                    return true; // more to come on the next call
                } catch (const std::exception & e) {
                    ctx->events.clear();
                    ctx->events.push_back(sse_frame(error_body(e.what(), "server_error", "engine_error")));
                    if (ctx->session) {
                        engine_ref->generate_finish(*ctx->session);
                        ctx->session.reset();
                    }
                    ctx->finished = true;
                    // drain the error event, then end
                    while (!ctx->events.empty()) {
                        if (!sink.is_writable() || !sink.write(ctx->events.front().data(), ctx->events.front().size())) {
                            break;
                        }
                        ctx->events.pop_front();
                    }
                    return false;
                }
            },
            [ctx](bool success) {
                if (!success) {
                    std::fprintf(stderr, "[xenon-engine] streaming request cancelled by client\n");
                }
            });
    });

    // ---- OpenAI-compatible chat ----
    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        if (!body.contains("messages") || !body["messages"].is_array()) {
            json_reply(res, 400, error_body("'messages' must be an array",
                                            "invalid_request_error", "bad_request"));
            return;
        }
        const bool stream = body.contains("stream") && body["stream"].is_boolean()
                          && body["stream"].get<bool>();
        if (stream) {
            if (!engine.has_chat_template()) {
                json_reply(res, 400, error_body("this model has no chat template; /v1/chat/completions "
                                                "is unavailable for it", "invalid_request_error", "no_chat_template"));
                return;
            }
            // SSE via a chunked content provider; ChatStream is stepped one unit
            // per provider call (same shape as the /generate stream) so deltas
            // flow as they are parsed and a dead socket cancels generation.
            auto ctx = std::make_shared<ChatStreamCtx>();
            ctx->body = std::move(body);
            res.set_chunked_content_provider(
                "text/event-stream",
                [engine_ref = &engine, ctx](size_t, httplib::DataSink & sink) -> bool {
                    try {
                        if (!ctx->started) {
                            ctx->started = true;
                            ctx->stream = std::make_unique<XenonEngine::ChatStream>(*engine_ref, ctx->body);
                        }
                        if (!ctx->finished && ctx->stream) {
                            if (!sink.is_writable()) {
                                ctx->cancelled = true;
                                ctx->stream->cancel(); // engine logs "cancelled", not "error"
                            }
                            if (!ctx->cancelled) {
                                if (!ctx->stream->step(
                                        [ctx](const std::string & frame) {
                                            ctx->events.push_back(frame);
                                            return true; // cancellation is checked between steps via is_writable
                                        })) {
                                    ctx->stream->finish([ctx](const std::string & frame) {
                                        ctx->events.push_back(frame);
                                        return true;
                                    });
                                    ctx->stream.reset();
                                    ctx->finished = true;
                                }
                            } else {
                                ctx->stream->finish([](const std::string &) { return false; });
                                ctx->stream.reset();
                                ctx->finished = true;
                            }
                        }
                        // flush whatever we have
                        while (!ctx->events.empty()) {
                            if (!sink.is_writable()
                                || !sink.write(ctx->events.front().data(), ctx->events.front().size())) {
                                ctx->cancelled = true;
                                if (ctx->stream) ctx->stream->cancel();
                                ctx->events.clear();
                                if (!ctx->finished && ctx->stream) {
                                    ctx->stream->finish([](const std::string &) { return false; });
                                    ctx->stream.reset();
                                    ctx->finished = true;
                                }
                                return false;
                            }
                            ctx->events.pop_front();
                        }
                        if (ctx->finished) {
                            // Clean chunked end (see the /generate stream): done()
                            // emits the chunked terminator; returning false here
                            // would be Canceled, not "finished".
                            sink.done();
                            return true;
                        }
                        return true; // more to come on the next call
                    } catch (const std::exception & e) {
                        ctx->events.clear();
                        ctx->events.push_back(sse_frame(error_body(e.what(), "server_error", "engine_error")));
                        if (ctx->stream) {
                            ctx->stream->cancel();
                            ctx->stream->finish([](const std::string &) { return false; });
                            ctx->stream.reset();
                        }
                        ctx->finished = true;
                        // drain the error event, then end
                        while (!ctx->events.empty()) {
                            if (!sink.is_writable() || !sink.write(ctx->events.front().data(), ctx->events.front().size())) {
                                break;
                            }
                            ctx->events.pop_front();
                        }
                        return false;
                    }
                },
                [ctx](bool success) {
                    if (!success) {
                        std::fprintf(stderr, "[xenon-engine] chat streaming request cancelled by client\n");
                    }
                });
            return;
        }
        if (!engine.has_chat_template()) {
            json_reply(res, 400, error_body("this model has no chat template; /v1/chat/completions "
                                            "is unavailable for it", "invalid_request_error", "no_chat_template"));
            return;
        }
        try {
            json response = engine.chat_complete(body);
            json_reply(res, 200, std::move(response));
        } catch (...) {
            engine_error_reply(res, std::current_exception());
        }
    });

    // ---- embeddings ----
    svr.Post("/embed", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            std::vector<std::string> texts;
            if (body.contains("input") && body["input"].is_string()) {
                texts.push_back(body["input"].get<std::string>());
            } else if (body.contains("input") && body["input"].is_array()) {
                for (const auto & t : body["input"]) {
                    if (!t.is_string()) {
                        json_reply(res, 400, error_body("'input' entries must be strings (0.1 bridge does text only)",
                                                        "invalid_request_error", "bad_request"));
                        return;
                    }
                    texts.push_back(t.get<std::string>());
                }
            } else {
                json_reply(res, 400, error_body("'input' (string or list) is required",
                                                "invalid_request_error", "bad_request"));
                return;
            }
            if (texts.empty()) {
                json_reply(res, 400, error_body("'input' must not be empty", "invalid_request_error", "bad_request"));
                return;
            }
            const bool add_special = body.contains("add_special") ? body["add_special"].get<bool>() : true;
            json out = engine.embed(texts, add_special);
            json_reply(res, 200, std::move(out));
        } catch (const std::exception & e) {
            engine_error_reply(res, std::current_exception());
        }
    });

    // ---- OpenAI embeddings: the OpenAI wire format over the same embedding
    // core /embed uses (the front proxies /v1/embeddings here verbatim). ----
    svr.Post("/v1/embeddings", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            std::vector<std::string> texts;
            if (body.contains("input") && body["input"].is_string()) {
                texts.push_back(body["input"].get<std::string>());
            } else if (body.contains("input") && body["input"].is_array()) {
                for (const auto & t : body["input"]) {
                    if (!t.is_string()) {
                        json_reply(res, 400, error_body("'input' entries must be strings",
                                                        "invalid_request_error", "bad_request"));
                        return;
                    }
                    texts.push_back(t.get<std::string>());
                }
            } else {
                json_reply(res, 400, error_body("'input' (string or list) is required",
                                                "invalid_request_error", "bad_request"));
                return;
            }
            if (texts.empty()) {
                json_reply(res, 400, error_body("'input' must not be empty",
                                                "invalid_request_error", "bad_request"));
                return;
            }
            const bool add_special = body.contains("add_special") ? body["add_special"].get<bool>() : true;
            json internal = engine.embed(texts, add_special);
            const int64_t n_tokens = internal.value("prompt_tokens", 0);
            json out = {
                {"object", "list"},
                {"data", json::array()},
                {"model", internal.value("model", engine.config().model_id)},
                {"usage", {{"prompt_tokens", n_tokens},
                            {"completion_tokens", 0},
                            {"total_tokens", n_tokens}}},
            };
            int index = 0;
            for (const auto & vec : internal["embeddings"]) {
                out["data"].push_back({{"object", "embedding"}, {"index", index++}, {"embedding", vec}});
            }
            json_reply(res, 200, std::move(out));
        } catch (...) {
            engine_error_reply(res, std::current_exception());
        }
    });

    // ---- tokenizer access (llama-server-compatible request/response shapes) ----
    svr.Post("/tokenize", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            if (!body.contains("content") || !body["content"].is_string()) {
                json_reply(res, 400, error_body("'content' (string) is required",
                                                "invalid_request_error", "bad_request"));
                return;
            }
            const bool add_special = body.contains("add_special") ? body["add_special"].get<bool>() : true;
            const bool parse_special = body.contains("parse_special") ? body["parse_special"].get<bool>() : true;
            const auto toks = engine.tokenize(body["content"].get<std::string>(), add_special, parse_special);
            json out = json::object();
            out["tokens"] = toks;
            json_reply(res, 200, std::move(out));
        } catch (...) {
            engine_error_reply(res, std::current_exception());
        }
    });
    svr.Post("/detokenize", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            if (!body.contains("tokens") || !body["tokens"].is_array()) {
                json_reply(res, 400, error_body("'tokens' (list of integers) is required",
                                                "invalid_request_error", "bad_request"));
                return;
            }
            std::vector<llama_token> tokens;
            for (const auto & t : body["tokens"]) {
                if (!t.is_number_integer()) {
                    json_reply(res, 400, error_body("'tokens' entries must be integers",
                                                    "invalid_request_error", "bad_request"));
                    return;
                }
                tokens.push_back(static_cast<llama_token>(t.get<int32_t>()));
            }
            json_reply(res, 200, {{"content", engine.detokenize(tokens)}});
        } catch (...) {
            engine_error_reply(res, std::current_exception());
        }
    });

    // ---- grammar conversion (JSON schema -> GBNF) ----
    svr.Post("/grammar", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            if (!body.contains("schema")) {
                json_reply(res, 400, error_body("'schema' (JSON Schema object) is required",
                                                "invalid_request_error", "bad_request"));
                return;
            }
            const std::string gbnf = engine.grammar_from_schema(body["schema"]);
            json_reply(res, 200, {{"grammar", gbnf}});
        } catch (const std::exception & e) {
            engine_error_reply(res, std::current_exception());
        }
    });

    // ---- branch management ----
    svr.Post("/branch/save", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try { body = json::parse(req.body); } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            const std::string name = body.value("branch", "");
            if (name.empty()) {
                json_reply(res, 400, error_body("'branch' is required", "invalid_request_error", "bad_request"));
                return;
            }
            engine.branch_save(name);
            json_reply(res, 200, {{"saved", name}});
        } catch (const std::exception & e) {
            engine_error_reply(res, std::current_exception());
        }
    });
    svr.Post("/branch/load", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try { body = json::parse(req.body); } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            const std::string name = body.value("branch", "");
            if (name.empty()) {
                json_reply(res, 400, error_body("'branch' is required", "invalid_request_error", "bad_request"));
                return;
            }
            engine.branch_load(name);
            json_reply(res, 200, {{"loaded", name}});
        } catch (const std::exception & e) {
            engine_error_reply(res, std::current_exception());
        }
    });
    svr.Post("/branch/remove", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try { if (!req.body.empty()) body = json::parse(req.body); } catch (const std::exception & e) {
            json_reply(res, 400, error_body(std::string("body is not JSON: ") + e.what(),
                                            "invalid_request_error", "bad_request"));
            return;
        }
        try {
            const std::string name = body.value("branch", "");
            if (name.empty()) {
                json_reply(res, 400, error_body("'branch' is required", "invalid_request_error", "bad_request"));
                return;
            }
            const bool save = body.contains("save") ? body["save"].get<bool>() : false;
            engine.branch_remove(name, save);
            json_reply(res, 200, {{"removed", name}});
        } catch (const std::exception & e) {
            engine_error_reply(res, std::current_exception());
        }
    });

    std::fprintf(stderr, "[xenon-engine] listening on http://%s:%d\n", host.c_str(), port);
    std::fflush(stderr);

    // Watchdog: when main signals stop_flag (SIGINT/SIGTERM), tell httplib to
    // finish the in-flight response and return from listen().
    std::atomic<bool> listen_failed{false};
    std::thread waiter([&] {
        while (!stop_flag.load() && !listen_failed.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        svr.stop();
    });

    const bool ok = svr.listen(host, port);
    listen_failed = true;
    waiter.join();
    return ok;
}

} // namespace xenon
