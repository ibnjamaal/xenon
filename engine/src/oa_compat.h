// Shared OpenAI-compat helpers for the engine's HTTP surface.
//
// Both the chat surface (chat_api.cpp) and the completions/tokenizer routes
// (http_api.cpp) need the same three things: OpenAI sampling-field mapping
// onto GenerateRequest, response-id generation, and SSE frame framing. They
// live here once so the wire contract cannot drift between routes.

#pragma once

#include <nlohmann/json.hpp>
#include <random>
#include <string>

#include "engine.h"

namespace xenon {

using json = nlohmann::json;

// Map OpenAI sampling/stop fields onto the engine's GenerateRequest. Only
// fields the request actually sets are touched; everything else keeps its safe
// default. Shared by /v1/chat/completions and /v1/completions (the field
// names coincide for everything except the prompt itself).
inline bool parse_oa_sampling(const json & request, GenerateRequest & req, std::string & err) {
    auto int_field = [&](const char * key, int32_t & dst) {
        if (request.contains(key) && !request[key].is_null()) {
            if (!request[key].is_number_integer()) { err = std::string("'") + key + "' must be an integer"; return false; }
            dst = request[key].get<int32_t>();
        }
        return true;
    };
    auto num_field = [&](const char * key, float & dst) {
        if (request.contains(key) && !request[key].is_null()) {
            if (!request[key].is_number()) { err = std::string("'") + key + "' must be a number"; return false; }
            dst = request[key].get<float>();
        }
        return true;
    };
    if (request.contains("max_tokens") && !request["max_tokens"].is_null()) {
        if (!int_field("max_tokens", req.n_predict)) return false;
    } else if (request.contains("max_completion_tokens") && !request["max_completion_tokens"].is_null()) {
        if (!int_field("max_completion_tokens", req.n_predict)) return false;
    }
    if (!num_field("temperature", req.temperature)) return false;
    if (!num_field("top_p", req.top_p)) return false;
    if (!num_field("presence_penalty", req.presence_penalty)) return false;
    if (!num_field("frequency_penalty", req.frequency_penalty)) return false;
    if (!int_field("top_k", req.top_k)) return false;  // non-standard but some clients send it
    if (request.contains("seed") && !request["seed"].is_null()) {
        if (!request["seed"].is_number()) { err = "'seed' must be an integer"; return false; }
        req.has_seed = true;
        req.seed = static_cast<uint32_t>(request["seed"].get<int64_t>());
    }
    if (request.contains("stop") && !request["stop"].is_null()) {
        req.stops.clear();
        if (request["stop"].is_string()) {
            req.stops.push_back(request["stop"].get<std::string>());
        } else if (request["stop"].is_array()) {
            for (const auto & s : request["stop"]) {
                if (!s.is_string()) { err = "'stop' entries must be strings"; return false; }
                req.stops.push_back(s.get<std::string>());
            }
        } else { err = "'stop' must be a string or list of strings"; return false; }
    }
    return true;
}

// Random response id, e.g. random_id("chatcmpl-", 24) -> "chatcmpl-<24 hex>".
inline std::string random_id(const std::string & prefix, size_t hex_len) {
    static const char * hexd = "0123456789abcdef";
    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<int> dist(0, 15);
    std::string s = prefix;
    for (size_t i = 0; i < hex_len; ++i) s.push_back(hexd[dist(rng)]);
    return s;
}

// One SSE frame ("data: <payload>\n\n"). The stream terminator is the raw
// "data: [DONE]\n\n" (not JSON) and is written by the streaming routes.
inline std::string sse_frame(const json & payload) {
    return "data: " + payload.dump() + "\n\n";
}

} // namespace xenon