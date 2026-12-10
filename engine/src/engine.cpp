// xenon-engine core: model lifecycle, KV pool with branches + disk tier,
// batch-1 single-flight generation with stop-aware incremental streaming,
// sampler chains, embeddings, and grammar conversion.

#include "engine.h"

#include <ggml.h>

#include <json.h>                    // llama.cpp common: common_json
#include <json-schema-to-grammar.h>  // llama.cpp common: json_schema_to_grammar

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <random>
#include <sstream>
#include <thread>

namespace xenon {

namespace fs = std::filesystem;
using clk = std::chrono::steady_clock;

static double secs_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

// Length of the longest valid UTF-8 prefix of buf (incomplete trailing
// sequences are held back, never shown).
static size_t utf8_valid_prefix(const std::string & buf) {
    const size_t n = buf.size();
    if (n == 0) return 0;
    for (size_t k = 1; k <= 4 && k <= n; ++k) {
        const unsigned char c = static_cast<unsigned char>(buf[n - k]);
        if ((c & 0xC0) != 0x80) { // lead byte, k-1 continuations before it
            const size_t need = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
            return (k < need) ? (n - k) : n;
        }
    }
    return n; // only continuations found: malformed, best effort
}

// Longest suffix of buf[0..valid) that is a strict prefix of any stop string,
// so a stop completing inside one token's output is caught before its bytes
// are shown (halogen's client-side holdback, generalized).
static size_t stop_holdback(const std::string & buf, size_t valid,
                            const std::vector<std::string> & stops) {
    size_t max_hold = 0;
    for (const auto & s : stops) {
        if (s.size() >= 2 && s.size() - 1 > max_hold) max_hold = s.size() - 1;
    }
    if (max_hold == 0 || valid == 0) return 0;
    max_hold = std::min(max_hold, valid);
    for (size_t h = max_hold; h >= 1; --h) {
        std::string_view suf(buf.data() + valid - h, h);
        for (const auto & s : stops) {
            if (s.size() > h && suf == std::string_view(s).substr(0, h)) return h;
        }
    }
    return 0;
}

static ggml_type cache_type_from_string(const std::string & s) {
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    return GGML_TYPE_F16; // default and fallback
}

// ---------------------------------------------------------------- lifecycle

XenonEngine::XenonEngine(const EngineConfig & cfg) : cfg_(cfg), started_(clk::now()) {
    if (cfg_.default_seed == 0) {
        std::random_device rd;
        cfg_.default_seed = (rd() | (static_cast<uint32_t>(rd()) << 16)) | 1u;
    }
}

XenonEngine::~XenonEngine() { unload(); }

void XenonEngine::load() {
    if (loaded_) return;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg_.n_gpu_layers; // negative = all layers
    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mp);
    if (!model_) {
        llama_backend_free();
        throw EngineError("failed to load model from " + cfg_.model_path);
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(cfg_.pool_positions);
    cp.n_batch = static_cast<uint32_t>(cfg_.n_batch);
    cp.n_ubatch = static_cast<uint32_t>(cfg_.n_ubatch);
    cp.n_threads = cfg_.n_threads;
    cp.n_threads_batch = cfg_.n_threads_batch;
    cp.n_seq_max = 256; // llama.cpp hard cap; branch seqs (1..kMaxBranchSeq) + ephemeral lanes
    // Unified KV: one shared ring of n_ctx positions instead of per-sequence
    // rings of n_ctx/n_seq_max. The engine is batch-1 and its own pool
    // accounting treats pool_positions as the shared budget across branch
    // tracks and ephemeral lanes — exactly "sequences share n_ctx". Without
    // this, llama.cpp divides n_ctx by n_seq_max (4096/256 -> 256 cells per
    // sequence), so any prompt chunk above that dies in find_slot
    // ("n_tokens = 512 > size = 256"), while total n_ctx silently inflates
    // to n_seq_max * n_ctx_seq.
    cp.kv_unified = true;
    cp.embeddings = cfg_.extract_embeddings;
    cp.type_k = cache_type_from_string(cfg_.cache_type_k);
    cp.type_v = cache_type_from_string(cfg_.cache_type_v);
    if (cfg_.pooling == "none") cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    else if (cfg_.pooling == "mean") cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    else if (cfg_.pooling == "cls") cp.pooling_type = LLAMA_POOLING_TYPE_CLS;
    else if (cfg_.pooling == "last") cp.pooling_type = LLAMA_POOLING_TYPE_LAST;
    else if (cfg_.pooling == "rank") cp.pooling_type = LLAMA_POOLING_TYPE_RANK;
    // "auto" (default): leave UNSPECIFIED so the model's own metadata decides

    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) {
        llama_model_free(model_);
        model_ = nullptr;
        llama_backend_free();
        throw EngineError("failed to initialize context for " + cfg_.model_path);
    }
    vocab_ = llama_model_get_vocab(model_);
    // Build the chat template engine so this engine can render chat templates
    // and parse tool calls itself (the OpenAI chat surface). Best-effort: a
    // model without a template simply leaves chat unavailable; raw /generate
    // still works.
    if (!chat_template().empty()) {
        try {
            tmpls_ = common_chat_templates_init(model_, "", "", "");
            log("chat template engine initialized");
        } catch (const std::exception & e) {
            log(std::string("chat template init failed: ") + e.what());
        }
    }
    loaded_ = true;
    log("loaded " + cfg_.model_id + " from " + cfg_.model_path +
        " (pool=" + std::to_string(cfg_.pool_positions) + " positions, batch=" +
        std::to_string(cfg_.n_batch) + ", gpu_layers=" + std::to_string(cfg_.n_gpu_layers) + ")");
}

void XenonEngine::unload() {
    if (!loaded_) return;
    tmpls_.reset();   // chat templates reference the model; free before it
    if (ctx_) { llama_free(ctx_); ctx_ = nullptr; }
    if (model_) { llama_model_free(model_); model_ = nullptr; }
    vocab_ = nullptr;
    llama_backend_free();
    loaded_ = false;
}

// ------------------------------------------------------------- branch state

double XenonEngine::now() const {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void XenonEngine::log(const std::string & msg) const {
    if (cfg_.verbose) {
        std::fprintf(stderr, "[xenon-engine] %s\n", msg.c_str());
        std::fflush(stderr);
    }
}

std::string XenonEngine::sanitize_for_file(const std::string & name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        out.push_back((std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' || c == '-') ? c : '_');
    }
    return out.empty() ? std::string("branch") : out;
}

int64_t XenonEngine::positions_used_locked() const {
    int64_t total = 0;
    for (const auto & [name, b] : branches_) total += static_cast<int64_t>(b.tokens.size());
    return total;
}

void XenonEngine::touch_branch_locked(const std::string & name, BranchInfo & b) {
    b.last_used = now();
    b.tick = ++lru_tick_;
    lru_index_[b.tick] = name;
}

BranchInfo & XenonEngine::branch_ref_locked(const std::string & name, bool create) {
    auto it = branches_.find(name);
    if (it != branches_.end()) return it->second;
    if (!create) throw EngineError("unknown branch '" + name + "'");
    if (next_branch_seq_ > kMaxBranchSeq && free_seqs_.empty()) {
        throw EngineBusy("branch sequence ids exhausted (kMaxBranchSeq=" + std::to_string(kMaxBranchSeq) + ")");
    }
    BranchInfo b;
    if (!free_seqs_.empty()) {
        b.seq = free_seqs_.back();
        free_seqs_.pop_back();
    } else {
        b.seq = next_branch_seq_++;
    }
    if (!cfg_.state_dir.empty()) {
        fs::create_directories(cfg_.state_dir);
        b.state_path = (fs::path(cfg_.state_dir) / (sanitize_for_file(name) + ".state")).string();
    }
    auto res = branches_.emplace(name, std::move(b));
    touch_branch_locked(name, res.first->second);
    return res.first->second;
}

void XenonEngine::restore_branch_locked(BranchInfo & b) {
    if (b.state_path.empty() || !fs::exists(b.state_path)) return;
    // Two-pass: the first call (tokens_out == nullptr) only reports the token
    // count; the second loads the tokens and restores the KV state. Both calls
    // write *n_token_count_out, so it must be a valid pointer every time, and
    // the token count (not the byte-oriented return value) bounds b.tokens.
    size_t count = 0;
    const size_t probe = llama_state_seq_load_file(ctx_, b.state_path.c_str(), b.seq,
                                                   nullptr, 0, &count);
    if (probe == 0 || count == 0) {
        throw EngineError("branch state '" + b.state_path + "' reports zero tokens");
    }
    std::vector<llama_token> buf(count);
    size_t loaded_count = 0;
    const size_t loaded = llama_state_seq_load_file(ctx_, b.state_path.c_str(), b.seq,
                                                    buf.data(), buf.size(), &loaded_count);
    if (loaded == 0 || loaded_count != count) {
        throw EngineError("failed to load branch state '" + b.state_path + "'");
    }
    b.tokens.assign(buf.begin(), buf.begin() + static_cast<ptrdiff_t>(loaded_count));
    branch_restorations_total_++;
    log("restored branch from disk: " + b.state_path + " (" + std::to_string(loaded_count) + " tokens)");
}

void XenonEngine::evict_branch_locked(const std::string & name) {
    auto it = branches_.find(name);
    if (it == branches_.end()) return;
    BranchInfo & b = it->second;
    std::string state_path = b.state_path;
    if (!cfg_.state_dir.empty()) {
        // save state to disk before dropping KV (halogen's disk tier)
        if (state_path.empty()) {
            state_path = (fs::path(cfg_.state_dir) / (sanitize_for_file(name) + ".state")).string();
        }
        const size_t n = llama_state_seq_save_file(ctx_, state_path.c_str(), b.seq,
                                                   b.tokens.data(), b.tokens.size());
        if (n > 0) {
            b.state_path = state_path;
            state_bytes_saved_ += static_cast<int64_t>(n);
        }
    }
    llama_memory_seq_rm(llama_get_memory(ctx_), b.seq, -1, -1);
    lru_index_.erase(b.tick);
    if (b.seq <= kMaxBranchSeq) free_seqs_.push_back(b.seq);
    const std::string saved = b.state_path;
    branches_.erase(it);
    branch_evictions_total_++;
    log("evicted branch '" + name + "'" + (saved.empty() ? " (KV dropped)" : " to disk tier: " + saved));
}

void XenonEngine::ensure_room_locked(int64_t needed) {
    while (positions_used_locked() + active_reserved_ + needed > pool_positions_locked()) {
        std::string victim;
        for (const auto & [tick, name] : lru_index_) {
            if (name == active_branch_) continue;
            const auto & b = branches_.at(name);
            if (b.pinned) continue;
            victim = name;
            break; // lru_index_ is ordered by tick: first match = least recently used
        }
        if (victim.empty()) {
            throw EngineBusy("kv pool full: " + std::to_string(needed) + " positions requested, " +
                             std::to_string(pool_positions_locked() - positions_used_locked() - active_reserved_) +
                             " free; every resident branch is pinned or in use");
        }
        evict_branch_locked(victim);
    }
}

// ------------------------------------------------------------- tokenization

std::vector<llama_token> XenonEngine::tokenize_locked(const std::string & text,
                                                      bool add_special, bool parse_special) {
    const int needed = -llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                                       nullptr, 0, add_special, parse_special);
    if (needed <= 0 && text.empty()) return {};
    if (needed <= 0) throw EngineError("tokenization failed for the prompt");
    std::vector<llama_token> tokens(static_cast<size_t>(needed));
    const int got = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                                   tokens.data(), static_cast<int32_t>(tokens.size()),
                                   add_special, parse_special);
    if (got < 0) throw EngineError("tokenization failed (buffer) for the prompt");
    tokens.resize(static_cast<size_t>(got));
    return tokens;
}

std::vector<llama_token> XenonEngine::tokenize(const std::string & text, bool add_special,
                                                bool parse_special) {
    std::lock_guard<std::mutex> lock(api_mtx_);
    if (!loaded_) throw EngineError("engine not loaded");
    return tokenize_locked(text, add_special, parse_special);
}

std::string XenonEngine::detokenize(const std::vector<llama_token> & tokens) {
    std::lock_guard<std::mutex> lock(api_mtx_);
    if (!loaded_) throw EngineError("engine not loaded");
    std::string out;
    char buf[256];
    for (const auto tok : tokens) {
        int32_t n = llama_token_to_piece(vocab_, tok, buf, sizeof(buf), 0, false);
        if (n < 0) {
            std::vector<char> big(static_cast<size_t>(-n));
            n = llama_token_to_piece(vocab_, tok, big.data(), static_cast<int32_t>(big.size()), 0, false);
            if (n > 0) out.append(big.data(), static_cast<size_t>(n));
        } else if (n > 0) {
            out.append(buf, static_cast<size_t>(n));
        }
    }
    return out;
}

// ---------------------------------------------------------------- sampling

llama_sampler * XenonEngine::build_sampler_locked(const GenerateRequest & req) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab_);

    if (req.repeat_penalty != 1.0f || req.frequency_penalty != 0.0f || req.presence_penalty != 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            n_vocab, /*penalty_last_n=*/64, req.repeat_penalty,
            req.frequency_penalty, req.presence_penalty));
    }
    if (req.dry_multiplier > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_dry(
            vocab_, req.dry_multiplier, /*dry_base=*/1.75f, /*dry_allowed_length=*/2,
            /*dry_penalty_last_n=*/2048, /*seq_breakers=*/nullptr, /*num_breakers=*/0));
    }
    if (!req.grammar.empty()) {
        // The GBNF convention (and the canonical common/sampling.cpp call) is
        // that the start symbol is "root"; passing nullptr here makes the
        // vendored sampler construct std::string from null and throw.
        llama_sampler * g = llama_sampler_init_grammar(vocab_, req.grammar.c_str(), "root");
        if (!g) {
            llama_sampler_free(chain);
            throw EngineError("the grammar could not be parsed (GBNF)");
        }
        llama_sampler_chain_add(chain, g);
    }
    if (req.top_k > 0) llama_sampler_chain_add(chain, llama_sampler_init_top_k(req.top_k));
    if (req.top_p < 1.0f) llama_sampler_chain_add(chain, llama_sampler_init_top_p(req.top_p, 1));
    if (req.min_p > 0.0f) llama_sampler_chain_add(chain, llama_sampler_init_min_p(req.min_p, 1));
    // Terminal sampler: exactly one of greedy (argmax, deterministic) or a
    // SEEDED dist sampler — never both. dist performs RNG distribution
    // sampling itself, so appending it after greedy re-randomizes every
    // request (the canonical split is common/sampling.cpp's
    // `greedy ? init_greedy() : init_dist(seed)`). Unseeded stochastic
    // requests reuse the engine's default_seed (random per engine start),
    // which keeps runs reproducible within a start, as EngineConfig documents.
    if (req.temperature > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(req.temperature));
        llama_sampler_chain_add(chain,
            llama_sampler_init_dist(req.has_seed ? req.seed : cfg_.default_seed));
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    }
    return chain;
}

// --------------------------------------------------------------- generation

std::unique_ptr<GenSession> XenonEngine::generate_begin(const GenerateRequest & req) {
    if (!loaded_) throw EngineError("engine not loaded");
    auto s = std::make_unique<GenSession>();
    s->lock = std::unique_lock<std::mutex>(api_mtx_, std::defer_lock);
    {
        // std::mutex has no try_lock_for: poll until the deadline (queueing is
        // rare and cheap compared to a generation).
        const auto deadline = std::chrono::steady_clock::now()
                            + std::chrono::duration<double>(cfg_.queue_timeout_s);
        bool got = false;
        while (!got) {
            got = s->lock.try_lock();
            if (got) break;
            if (std::chrono::steady_clock::now() >= deadline) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!got) {
            queue_rejects_total_++;
            throw EngineBusy("the engine is busy: the batch-1 queue had no room within " +
                             std::to_string(cfg_.queue_timeout_s) + " s");
        }
    }
    busy_ = true;
    try {
        s->req = req;
        s->t_session_start = clk::now();
        if (s->req.n_predict < 0) s->req.n_predict = 0;
        if (s->req.n_predict > cfg_.max_tokens_cap) s->req.n_predict = cfg_.max_tokens_cap;

        // branch resolution (+ transparent disk-tier restore)
        if (!s->req.branch.empty()) {
            BranchInfo & b = branch_ref_locked(s->req.branch, true);
            if (s->req.branch_pin) b.pinned = true;
            if (b.tokens.empty() && !b.state_path.empty() && fs::exists(b.state_path)) {
                restore_branch_locked(b);
            }
            s->seq = b.seq;
            s->ephemeral = false;
            s->branch_name = s->req.branch;
            s->branch_base = static_cast<int64_t>(b.tokens.size());
            active_branch_ = s->req.branch;
            touch_branch_locked(s->req.branch, b);
        } else {
            s->seq = kEphemeralGenSeq;
            s->ephemeral = true;
            s->branch_base = 0;
        }

        // tokenize
        if (!s->req.tokens.empty()) {
            s->prompt_tokens = s->req.tokens;
        } else if (!s->req.prompt.empty()) {
            s->prompt_tokens = tokenize_locked(s->req.prompt, s->req.add_special, s->req.parse_special);
        }
        if (s->prompt_tokens.empty()) {
            throw EngineError("empty prompt: /generate needs a non-empty 'prompt' or 'tokens'");
        }

        // pool room: evict LRU branches, then clamp n_predict to what fits
        ensure_room_locked(static_cast<int64_t>(s->prompt_tokens.size()) + 1);
        const int64_t free_after = pool_positions_locked()
            - positions_used_locked() - static_cast<int64_t>(s->branch_base)
            - static_cast<int64_t>(s->prompt_tokens.size());
        if (static_cast<int64_t>(s->req.n_predict) > free_after) {
            s->req.n_predict = static_cast<int32_t>(std::max<int64_t>(0, free_after));
        }

        s->positions.resize(s->prompt_tokens.size());
        for (size_t i = 0; i < s->prompt_tokens.size(); ++i) {
            s->positions[i] = static_cast<llama_pos>(s->branch_base + static_cast<int64_t>(i));
        }
        s->usage.tokens_evaluated = static_cast<int32_t>(s->prompt_tokens.size());
        active_reserved_ = static_cast<int64_t>(s->prompt_tokens.size()) + s->req.n_predict;
        s->phase = GenPhase::PREFILL;
        s->prompt_idx = 0;
        return s;
    } catch (...) {
        busy_ = false;
        active_reserved_ = 0;
        active_branch_.clear();
        throw;
    }
}

bool XenonEngine::generate_step(GenSession & s, const DeltaCallback & on_delta) {
    // RAII guard: finalize usage timing on every exit path (normal return
    // and exception). Rates are session-wall based — see finalize_usage_timing.
    struct FinalizeGuard {
        XenonEngine * engine;
        GenSession * session;
        ~FinalizeGuard() { engine->finalize_usage_timing(*session); }
    } guard{this, &s};
    return step_once(s, on_delta);
}

bool XenonEngine::step_once(GenSession & s, const DeltaCallback & on_delta) {
    if (s.phase == GenPhase::DONE) return false;
    if (!s.lock.owns_lock()) throw EngineError("session was not admitted (lock not held)");
    if (s.cancelled) { s.phase = GenPhase::DONE; return false; }

    if (s.phase == GenPhase::PREFILL) {
        const size_t remaining = s.prompt_tokens.size() - s.prompt_idx;
        // Chunk at n_ubatch (not n_batch): llama.cpp splits larger calls into
        // micro-batches internally, and hybrid-attention models (qwen4exp et
        // al) fail to prepare multi-ubatch attention batches —
        // LLAMA_MEMORY_STATUS_FAILED_PREPARE -> rv=1 "could not find a KV
        // slot" (llama-context.cpp). Single-ubatch calls always prepare fine.
        const size_t chunk = std::min(remaining, static_cast<size_t>(std::max(1, cfg_.n_ubatch)));
        if (s.prompt_idx == 0) s.t_prefill_start = clk::now();
        const bool last_chunk = (s.prompt_idx + chunk >= s.prompt_tokens.size());

        llama_batch batch = {};
        std::vector<int32_t> n_seq(chunk, 1);
        llama_seq_id seq_one[1] = { s.seq };
        std::vector<llama_seq_id *> seq_ptrs(chunk, seq_one);
        std::vector<int8_t> logits(chunk, 0);
        if (last_chunk && s.req.n_predict > 0) logits[chunk - 1] = 1;

        batch.n_tokens = static_cast<int32_t>(chunk);
        batch.token = &s.prompt_tokens[s.prompt_idx];
        batch.pos = &s.positions[s.prompt_idx];
        batch.n_seq_id = n_seq.data();
        batch.seq_id = seq_ptrs.data();
        batch.logits = logits.data();

        const int rv = llama_decode(ctx_, batch);
        if (rv != 0) {
            throw EngineError("llama_decode failed during prefill (rv=" + std::to_string(rv) + ")");
        }
        s.prompt_idx += chunk;
        if (s.prompt_idx >= s.prompt_tokens.size()) {
            // Session-wall prefill rate: per-chunk llama_decode timing only
            // measures kernel launch overhead on async-completing schedulers.
            s.usage.prefill_s = secs_between(s.t_prefill_start, clk::now());
            s.usage.prefill_t_s = s.usage.prefill_s > 0
                ? static_cast<double>(s.usage.tokens_evaluated) / s.usage.prefill_s : 0.0;
            if (s.req.n_predict <= 0) {
                s.usage.finish_reason = "length";
                s.phase = GenPhase::DONE;
                return false;
            }
            s.phase = GenPhase::DECODE;
            s.smpl = build_sampler_locked(s.req);
            s.t_decode_start = clk::now();
        }
        return true;
    }

    // ---- DECODE phase ----
    if (s.have_pending) {
        // commit the previously sampled token so the next sample has logits
        llama_batch batch = {};
        llama_seq_id seq_one[1] = { s.seq };
        llama_seq_id * seq_ptrs[1] = { seq_one };
        int32_t n_seq_one[1] = { 1 };
        int8_t one_logit[1] = { 1 };
        llama_token tok = s.pending_token;
        llama_pos pos = static_cast<llama_pos>(
            s.branch_base + static_cast<int64_t>(s.prompt_tokens.size())
            + static_cast<int64_t>(s.decoded_generated.size()));
        batch.n_tokens = 1;
        batch.token = &tok;
        batch.pos = &pos;
        batch.n_seq_id = n_seq_one;
        batch.seq_id = seq_ptrs;
        batch.logits = one_logit;
        const int rv = llama_decode(ctx_, batch);
        if (rv != 0) {
            throw EngineError("llama_decode failed during generation (rv=" + std::to_string(rv) + ")");
        }
        s.decoded_generated.push_back(tok);
        s.have_pending = false;
    }

    if (static_cast<size_t>(s.req.n_predict) <= s.generated) {
        s.usage.finish_reason = "length";
        s.phase = GenPhase::DONE;
        return false;
    }

    const llama_token tok = llama_sampler_sample(s.smpl, ctx_, -1);
    if (llama_vocab_is_eog(vocab_, tok)) {
        s.usage.finish_reason = "eos";
        s.phase = GenPhase::DONE;
        return false;
    }
    s.generated++;
    s.usage.tokens_predicted = static_cast<int32_t>(s.generated);

    // render + emit with UTF-8 and stop holdback
    char piece_buf[256];
    int32_t n = llama_token_to_piece(vocab_, tok, piece_buf, sizeof(piece_buf), 0, false);
    if (n < 0) {
        std::vector<char> big(static_cast<size_t>(-n));
        n = llama_token_to_piece(vocab_, tok, big.data(), static_cast<int32_t>(big.size()), 0, false);
        if (n > 0) s.text_buf.append(big.data(), static_cast<size_t>(n));
    } else if (n > 0) {
        s.text_buf.append(piece_buf, static_cast<size_t>(n));
    }

    if (on_delta) {
        const size_t valid = utf8_valid_prefix(s.text_buf);
        for (const auto & stop : s.req.stops) {
            if (stop.empty()) continue;
            const size_t hit = s.text_buf.find(stop, s.emitted);
            if (hit != std::string::npos) {
                if (hit > s.emitted) {
                    if (!on_delta(s.text_buf.substr(s.emitted, hit - s.emitted))) {
                        s.cancelled = true;
                        s.usage.finish_reason = "cancelled";
                        s.phase = GenPhase::DONE;
                        return false;
                    }
                }
                s.emitted = hit;
                s.usage.finish_reason = "stop";
                s.phase = GenPhase::DONE;
                return false; // the stop token is not committed to KV (matches halogen's truncation)
            }
        }
        const size_t hold = stop_holdback(s.text_buf, valid, s.req.stops);
        const size_t emit_upto = valid - hold;
        if (emit_upto > s.emitted) {
            const std::string out = s.text_buf.substr(s.emitted, emit_upto - s.emitted);
            s.emitted = emit_upto;
            if (!on_delta(out)) {
                s.cancelled = true;
                s.usage.finish_reason = "cancelled";
                s.phase = GenPhase::DONE;
                return false;
            }
        }
    }

    if (static_cast<size_t>(s.req.n_predict) > s.generated) {
        s.pending_token = tok;
        s.have_pending = true;
    }
    return true;
}

void XenonEngine::finalize_usage_timing(GenSession & s) {
    if (s.timing_finalized || s.phase != GenPhase::DONE) return;
    s.timing_finalized = true;
    // Decode rate from session wall time: per-step llama_decode timing only
    // measures kernel-launch overhead on async-completing schedulers
    // (observed ~0.8 ms/token on a 35B MoE — physically impossible). The
    // honest client-visible rate spans the whole decode phase; t_decode_start
    // is set when the phase begins.
    if (!s.decoded_generated.empty()) {
        const double wall = secs_between(s.t_decode_start, clk::now());
        if (wall > 1e-9) {
            s.usage.decode_s = wall;
            s.usage.decode_t_s = static_cast<double>(s.decoded_generated.size()) / wall;
        }
    }
}

void XenonEngine::generate_finish(GenSession & s) {
    if (!s.lock.owns_lock()) return; // idempotent
    if (s.usage.finish_reason.empty()) {
        s.usage.finish_reason = s.cancelled ? "cancelled" : "error";
    }

    if (!s.ephemeral) {
        auto it = branches_.find(s.branch_name);
        if (it != branches_.end()) {
            BranchInfo & b = it->second;
            // KV truth = prior history + prompt + generated tokens that were decoded
            b.tokens.insert(b.tokens.end(), s.prompt_tokens.begin(), s.prompt_tokens.end());
            b.tokens.insert(b.tokens.end(), s.decoded_generated.begin(), s.decoded_generated.end());
            touch_branch_locked(s.branch_name, b);
        }
    } else if (s.seq == kEphemeralGenSeq) {
        llama_memory_seq_rm(llama_get_memory(ctx_), s.seq, -1, -1);
    }

    if (s.smpl) {
        llama_sampler_free(s.smpl);
        s.smpl = nullptr;
    }

    requests_total_++;
    prompt_tokens_total_ += s.usage.tokens_evaluated;
    generated_tokens_total_ += s.usage.tokens_predicted;
    if (s.usage.prefill_s > 0 && s.usage.tokens_evaluated > 0) {
        last_prefill_t_s_ = static_cast<double>(s.usage.tokens_evaluated) / s.usage.prefill_s;
    }
    if (s.usage.decode_s > 0 && !s.decoded_generated.empty()) {
        last_decode_t_s_ = static_cast<double>(s.decoded_generated.size()) / s.usage.decode_s;
    }
    log("generate finished: " + s.usage.finish_reason + " (" +
        std::to_string(s.usage.tokens_evaluated) + " prompt + " +
        std::to_string(s.usage.tokens_predicted) + " generated tokens)");

    s.phase = GenPhase::DONE;
    active_reserved_ = 0;
    active_branch_.clear();
    busy_ = false;
    s.lock.unlock();
}

GenerateUsage XenonEngine::generate_sync(const GenerateRequest & req, std::string & out) {
    auto s = generate_begin(req);
    try {
        while (generate_step(*s, [&out](const std::string & delta) {
            out += delta;
            return true;
        })) {
            // keep stepping until DONE
        }
    } catch (...) {
        generate_finish(*s);
        throw;
    }
    const GenerateUsage usage = s->usage;
    generate_finish(*s);
    return usage;
}

// --------------------------------------------------------------- embeddings

json XenonEngine::embed(const std::vector<std::string> & texts, bool add_special) {
    std::lock_guard<std::mutex> lock(api_mtx_);
    if (!loaded_) throw EngineError("engine not loaded");
    embed_requests_total_++;
    const int32_t n_embd = llama_model_n_embd(model_);
    json embeddings = json::array();
    int64_t total_tokens = 0;

    for (const auto & text : texts) {
        auto toks = tokenize_locked(text, add_special, true);
        if (toks.empty()) throw EngineError("empty embedding input");
        total_tokens += static_cast<int64_t>(toks.size());
        ensure_room_locked(static_cast<int64_t>(toks.size()));

        for (size_t i = 0; i < toks.size();) {
            const size_t chunk = std::min(toks.size() - i, static_cast<size_t>(std::max(1, cfg_.n_batch)));
            llama_batch batch = {};
            llama_seq_id seq_one[1] = { kEphemeralEmbedSeq };
            std::vector<llama_seq_id *> seq_ptrs(chunk, seq_one);
            std::vector<int32_t> n_seq(chunk, 1);
            std::vector<int8_t> logits(chunk, 0);
            std::vector<llama_pos> pos(chunk);
            for (size_t j = 0; j < chunk; ++j) pos[j] = static_cast<llama_pos>(i + j);
            batch.n_tokens = static_cast<int32_t>(chunk);
            batch.token = &toks[i];
            batch.pos = pos.data();
            batch.n_seq_id = n_seq.data();
            batch.seq_id = seq_ptrs.data();
            batch.logits = logits.data();
            const int rv = llama_decode(ctx_, batch);
            if (rv != 0) {
                llama_memory_seq_rm(llama_get_memory(ctx_), kEphemeralEmbedSeq, -1, -1);
                throw EngineError("decode failed for embedding input (rv=" + std::to_string(rv) + ")");
            }
            i += chunk;
        }

        const float * emb = llama_get_embeddings_seq(ctx_, kEphemeralEmbedSeq);
        if (!emb) {
            llama_memory_seq_rm(llama_get_memory(ctx_), kEphemeralEmbedSeq, -1, -1);
            throw EngineError("the engine produced no embeddings: pooling is NONE "
                              "(start xenon-engine with --extract-embeddings / --pooling)");
        }
        json vec = json::array();
        for (int32_t k = 0; k < n_embd; ++k) vec.push_back(emb[k]);
        embeddings.push_back(std::move(vec));
        llama_memory_seq_rm(llama_get_memory(ctx_), kEphemeralEmbedSeq, -1, -1);
    }
    embed_tokens_total_ += total_tokens;
    return {{"embeddings", std::move(embeddings)}, {"model", cfg_.model_id},
            {"prompt_tokens", total_tokens}};
}

// ----------------------------------------------------------- branch public

json XenonEngine::branch_list() {
    std::lock_guard<std::mutex> lock(api_mtx_);
    json arr = json::array();
    for (const auto & [name, b] : branches_) {
        arr.push_back({{"name", name}, {"seq", b.seq},
                       {"tokens", static_cast<int64_t>(b.tokens.size())},
                       {"last_used", b.last_used}, {"pinned", b.pinned},
                       {"has_state", !b.state_path.empty() && fs::exists(b.state_path)}});
    }
    return {{"branches", std::move(arr)}, {"pool_positions", cfg_.pool_positions},
            {"positions_used", positions_used_locked()}};
}

void XenonEngine::branch_save(const std::string & name) {
    std::lock_guard<std::mutex> lock(api_mtx_);
    auto it = branches_.find(name);
    if (it == branches_.end()) throw EngineError("branch '" + name + "' is not resident");
    BranchInfo & b = it->second;
    if (cfg_.state_dir.empty()) throw EngineError("no state_dir configured: disk tier is off");
    fs::create_directories(cfg_.state_dir);
    const std::string path = (fs::path(cfg_.state_dir) / (sanitize_for_file(name) + ".state")).string();
    const size_t n = llama_state_seq_save_file(ctx_, path.c_str(), b.seq,
                                               b.tokens.data(), b.tokens.size());
    if (n == 0) throw EngineError("state save failed for branch '" + name + "'");
    b.state_path = path;
    state_bytes_saved_ += static_cast<int64_t>(n);
    log("saved branch '" + name + "' (" + std::to_string(n) + " bytes) to " + path);
}

void XenonEngine::branch_load(const std::string & name) {
    std::lock_guard<std::mutex> lock(api_mtx_);
    if (branches_.count(name)) return; // already resident
    BranchInfo & b = branch_ref_locked(name, true);
    if (!b.state_path.empty() && fs::exists(b.state_path)) {
        restore_branch_locked(b);
    }
}

void XenonEngine::branch_remove(const std::string & name, bool save_first) {
    std::lock_guard<std::mutex> lock(api_mtx_);
    if (name == active_branch_) throw EngineBusy("branch '" + name + "' is in use by the live session");
    auto it = branches_.find(name);
    if (it == branches_.end()) return;
    if (save_first && !cfg_.state_dir.empty()) {
        BranchInfo & b = it->second;
        const std::string path = (fs::path(cfg_.state_dir) / (sanitize_for_file(name) + ".state")).string();
        const size_t n = llama_state_seq_save_file(ctx_, path.c_str(), b.seq,
                                                   b.tokens.data(), b.tokens.size());
        if (n > 0) { b.state_path = path; state_bytes_saved_ += static_cast<int64_t>(n); }
    }
    const llama_seq_id seq = it->second.seq;
    const uint64_t tick = it->second.tick;
    branches_.erase(it);
    lru_index_.erase(tick);
    if (seq <= kMaxBranchSeq) free_seqs_.push_back(seq);
    llama_memory_seq_rm(llama_get_memory(ctx_), seq, -1, -1);
    log("removed branch '" + name + "'");
}

void XenonEngine::save_all_branches() {
    std::lock_guard<std::mutex> lock(api_mtx_);
    if (cfg_.state_dir.empty()) return;
    fs::create_directories(cfg_.state_dir);
    for (auto & [name, b] : branches_) {
        const std::string path = (fs::path(cfg_.state_dir) / (sanitize_for_file(name) + ".state")).string();
        const size_t n = llama_state_seq_save_file(ctx_, path.c_str(), b.seq,
                                                   b.tokens.data(), b.tokens.size());
        if (n > 0) { b.state_path = path; state_bytes_saved_ += static_cast<int64_t>(n); }
    }
}

// ---------------------------------------------------------------- grammar

std::string XenonEngine::grammar_from_schema(const json & schema) {
    try {
        common_json cj = common_json::parse(schema.dump());
        return json_schema_to_grammar(cj, false);
    } catch (const std::exception & e) {
        throw EngineError(std::string("schema conversion failed: ") + e.what());
    }
}

// ----------------------------------------------------------- introspection

std::string XenonEngine::chat_template() const {
    if (!model_) return "";
    const char * t = llama_model_chat_template(model_, nullptr);
    return t ? std::string(t) : std::string();
}

bool XenonEngine::has_chat_template() const {
    return !chat_template().empty();
}

json XenonEngine::props() const {
    json p = {
        {"engine", "xenon-engine"},
        {"engine_version", "0.2.0"},
        {"model_id", cfg_.model_id},
        {"model_path", cfg_.model_path},
        {"pool_positions", cfg_.pool_positions},
        {"n_batch", cfg_.n_batch},
        {"n_ubatch", cfg_.n_ubatch},
        {"n_gpu_layers", cfg_.n_gpu_layers},
        {"cache_type_k", cfg_.cache_type_k},
        {"cache_type_v", cfg_.cache_type_v},
        {"state_dir", cfg_.state_dir},
        {"branch_max", cfg_.branch_max},
        {"extract_embeddings", cfg_.extract_embeddings},
        {"pooling", cfg_.pooling},
    };
    if (model_) {
        p["vocab_size"] = vocab_ ? llama_vocab_n_tokens(vocab_) : 0;
        p["n_embd"] = llama_model_n_embd(model_);
    }
    const std::string tmpl = chat_template();
    if (tmpl.empty()) {
        p["chat_template"] = json();
    } else {
        p["chat_template"] = tmpl;
    }
    return p;
}

json XenonEngine::health() {
    std::lock_guard<std::mutex> lock(api_mtx_);
    json branches = json::array();
    for (const auto & [name, b] : branches_) {
        branches.push_back({{"name", name}, {"tokens", static_cast<int64_t>(b.tokens.size())},
                            {"last_used", b.last_used}, {"pinned", b.pinned},
                            {"has_state", !b.state_path.empty() && fs::exists(b.state_path)}});
    }
    return {
        {"status", "ok"},
        {"model_id", cfg_.model_id},
        {"busy", busy_.load()},
        {"uptime_s", std::chrono::duration<double>(clk::now() - started_).count()},
        {"pool", {{"positions_total", cfg_.pool_positions},
                  {"positions_used", positions_used_locked()},
                  {"branches_resident", static_cast<int64_t>(branches_.size())}}},
        {"branches", std::move(branches)},
        {"queue", {{"depth", busy_.load() ? 1 : 0}, {"timeout_s", cfg_.queue_timeout_s}}},
        {"metrics", metrics_json()},
    };
}

json XenonEngine::metrics_json() {
    return {
        {"requests_total", requests_total_.load()},
        {"prompt_tokens_total", prompt_tokens_total_.load()},
        {"generated_tokens_total", generated_tokens_total_.load()},
        {"queue_rejects_total", queue_rejects_total_.load()},
        {"branch_evictions_total", branch_evictions_total_.load()},
        {"branch_restorations_total", branch_restorations_total_.load()},
        {"state_bytes_saved", state_bytes_saved_.load()},
        {"embed_requests_total", embed_requests_total_.load()},
        {"embed_tokens_total", embed_tokens_total_.load()},
        {"last_prefill_t_s", last_prefill_t_s_},
        {"last_decode_t_s", last_decode_t_s_},
    };
}

} // namespace xenon
