// xenon-engine: the open inference engine behind xenon.
//
// Pure inference service for ONE GGUF model per process, in the shape halogen's
// flash engine serves: batch-1 single-flight decode, a resident KV position
// pool shared by named branches (conversation resume tracks), an optional
// disk tier for evicted branch state, stop-sequence-aware incremental
// streaming, a request-scoped sampler chain (including GBNF grammars), and
// embeddings.
//
// It deliberately does NOT do chat templates or tool parsing — the xenon front
// owns those (same split halogen runs: serve_api.py renders, the engine
// infers). Everything here is standard GGUF + llama.cpp's open kernels; the
// Strix Halo speed story comes from the backend choice (HIP/Vulkan) plus the
// architecture below.
//
// Generation is session-based so the HTTP layer can stream deltas as they are
// produced and honour client disconnects as cancellations:
//
//   auto *s = engine.generate_begin(req);      // queues, resolves branch, tokenizes
//   while (engine.generate_step(s, on_delta)) {}  // one prefill chunk / one token per call
//   engine.generate_finish(s);                 // KV bookkeeping, frees everything
//
// The engine mutex is held for the whole session (batch-1, halogen-style):
// concurrent requests queue up to queue_timeout_s, then get EngineBusy.

#pragma once

#include <llama.h>

#include <chat.h>                 // llama-common chat machinery (templates, tool parsing)
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace xenon {

using json = nlohmann::json;

struct EngineConfig {
    std::string model_path;                 // GGUF file
    std::string model_id = "xenon";         // advertised in /props and logs
    std::string host = "127.0.0.1";
    int port = 8730;

    // KV pool: total resident positions, shared by all branches (halogen's
    // HALOGEN_KV_POOL_POSITIONS equivalent).
    int32_t pool_positions = 32768;
    int32_t n_batch = 2048;
    int32_t n_ubatch = 512;
    int32_t n_threads = 0;                  // 0 = llama.cpp auto
    int32_t n_threads_batch = 0;
    int32_t n_gpu_layers = -1;             // negative = all layers (llama.cpp semantics)
    std::string cache_type_k = "f16";
    std::string cache_type_v = "f16";

    // Disk tier + branches (halogen's CACHE_DIR / CACHE_BRANCHES equivalent).
    std::string state_dir;                  // "" = no disk tier
    int branch_max = 8;                     // LRU cap on resident branches; 0 = unlimited

    // Queueing (halogen's batch-1 + queue-timeout semantics).
    double queue_timeout_s = 3600.0;
    int32_t max_tokens_cap = 65536;         // server-side ceiling on n_predict

    // Embeddings/rerank support for this engine instance (front sets these
    // from the registry task).
    bool extract_embeddings = false;
    std::string pooling = "auto";          // auto|none|mean|cls|last|rank

    uint32_t default_seed = 0;             // 0 = random per engine start

    bool verbose = false;
};

struct GenerateRequest {
    std::string prompt;                     // template-rendered prompt text (front renders)
    std::vector<llama_token> tokens;        // OR pre-tokenized input
    bool add_special = false;               // prepend BOS/EOS per model config
    bool parse_special = true;              // template output contains special-token text

    int32_t n_predict = 512;

    // sampling (defaults chosen so an omitted field means "off")
    float temperature = 0.0f;               // <= 0 = greedy
    int32_t top_k = 0;                      // 0 = disabled
    float top_p = 1.0f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    float dry_multiplier = 0.0f;
    bool has_seed = false;
    uint32_t seed = 0;

    std::vector<std::string> stops;
    std::string grammar;                    // GBNF (empty = unconstrained)

    std::string branch;                     // "" = ephemeral (KV freed after)
    bool branch_pin = false;
};

enum class GenPhase { PREFILL, DECODE, DONE };

struct GenerateUsage {
    int32_t tokens_evaluated = 0;           // prompt tokens processed
    int32_t tokens_predicted = 0;           // tokens generated (sampled)
    int32_t tokens_decoded = 0;             // generated tokens committed to KV
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double prefill_t_s = 0.0;               // tokens/second
    double decode_t_s = 0.0;
    std::string finish_reason;              // stop | length | eos | cancelled
};

// Streaming delta callback (UTF-8 text). Return false to cancel.
using DeltaCallback = std::function<bool(const std::string & utf8_delta)>;

struct GenSession {
    GenerateRequest req;
    std::unique_lock<std::mutex> lock;      // held for the session's whole life
    llama_seq_id seq = -1;
    bool ephemeral = true;
    std::string branch_name;

    std::vector<llama_token> prompt_tokens;
    std::vector<llama_pos> positions;       // pos[i] for prompt_tokens[i]
    size_t prompt_idx = 0;
    size_t generated = 0;                   // sampled tokens
    bool have_pending = false;              // pending_token awaits a decode call
    llama_token pending_token = 0;
    std::vector<llama_token> decoded_generated; // generated tokens committed to KV
    int64_t branch_base = 0;                // KV positions before this request

    GenPhase phase = GenPhase::PREFILL;
    llama_sampler * smpl = nullptr;         // owned when non-null
    std::string text_buf;                   // decoded output bytes
    size_t emitted = 0;                     // bytes handed to the callback
    GenerateUsage usage;
    bool cancelled = false;
    std::string error;

    std::chrono::steady_clock::time_point t_prefill_start;
    std::chrono::steady_clock::time_point t_decode_start;
    std::chrono::steady_clock::time_point t_session_start;
    // Set once usage timing has been finalized; makes finalize idempotent.
    bool timing_finalized = false;
};

struct BranchInfo {
    llama_seq_id seq = -1;
    std::vector<llama_token> tokens;        // full KV-truth token history (for state save)
    double last_used = 0.0;                 // epoch seconds (display only)
    uint64_t tick = 0;                      // LRU ordering key (monotonic)
    bool pinned = false;
    std::string state_path;                 // disk-tier file ("" = none)
};

struct EngineError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct EngineBusy : EngineError {
    using EngineError::EngineError;
};

class XenonEngine {
public:
    explicit XenonEngine(const EngineConfig & cfg);
    ~XenonEngine();

    void load();
    void unload();

    // Session-based generation (see header comment). Each throws EngineError
    // (EngineBusy for queue/pool pressure) on failure.
    std::unique_ptr<GenSession> generate_begin(const GenerateRequest & req);
    // Advance one unit (one prefill chunk or one token). Returns false when
    // the session is complete (check usage.finish_reason). Emits deltas via
    // on_delta (may be null for text-collecting callers... those use
    // generate_sync instead).
    // Thin wrapper around step_once: guarantees usage timing is finalized
    // (session-wall rates) on every exit path, including exceptions.
    bool generate_step(GenSession & s, const DeltaCallback & on_delta);
    // Idempotent: KV bookkeeping, sampler free, metrics, releases the mutex.
    void generate_finish(GenSession & s);

    // Synchronous convenience: full generation, text collected into `out`.
    GenerateUsage generate_sync(const GenerateRequest & req, std::string & out);

    // Embeddings (pooling per model metadata / --pooling config).
    json embed(const std::vector<std::string> & texts, bool add_special);

    // Tokenizer access for the /tokenize and /detokenize routes. Each takes
    // the engine mutex; detokenize maps tokens back to UTF-8 text.
    std::vector<llama_token> tokenize(const std::string & text, bool add_special,
                                      bool parse_special);
    std::string detokenize(const std::vector<llama_token> & tokens);

    // Branch management (each takes the engine mutex).
    json branch_list();
    void branch_save(const std::string & name);
    void branch_load(const std::string & name);
    void branch_remove(const std::string & name, bool save_first);
    void save_all_branches();

    // JSON schema -> GBNF grammar (llama.cpp's common converter).
    std::string grammar_from_schema(const json & schema);

    // --- OpenAI-compatible chat surface (llama-common chat machinery) -------
    // The engine renders chat templates, parses tool calls and shapes OpenAI
    // wire format itself, so the Python front stays a thin lazy-load/router
    // proxy. `request` is the raw OpenAI body (messages, tools, sampling...).
    //
    // chat_complete: non-streaming. Returns a full OpenAI chat.completion JSON.
    // Streaming lives in ChatStream below (the HTTP layer drives it one step at
    // a time so deltas flow as they are produced).
    json chat_complete(const json & request);

    // Incremental chat streaming. ChatStream renders the prompt, owns one
    // batch-1 generation session and the llama-common output parser, and turns
    // raw token deltas into OpenAI chat.completion.chunk SSE frames. The HTTP
    // layer drives it one step() per chunked-provider call (same shape as the
    // /generate stream) so deltas flow as produced and a dead socket cancels.
    class ChatStream {
    public:
        ChatStream(XenonEngine & engine, const json & request);
        ~ChatStream();
        ChatStream(const ChatStream &) = delete;
        ChatStream & operator=(const ChatStream &) = delete;

        // Advance one generation unit (one prefill chunk or one token). Invokes
        // on_frame for each parsed SSE frame (role header first, then content /
        // reasoning / tool_call deltas). Returns false once generation is done
        // (the caller must then call finish()).
        bool step(const std::function<bool(const std::string &)> & on_frame);
        // Parse the tail, emit the terminal frame (finish_reason + usage + [DONE])
        // and release the generation session. Idempotent. On a cancelled stream
        // it only releases the session (no frames).
        void finish(const std::function<bool(const std::string &)> & on_frame);
        // Signal a dead client: generation stops and the session is logged as
        // cancelled, not error. Safe to call at any point, including twice.
        void cancel();

        bool cancelled() const { return cancelled_; }

    private:
        void emit_role_header(const std::function<bool(const std::string &)> & on_frame);
        bool handle_delta(const std::string & delta,
                          const std::function<bool(const std::string &)> & on_frame);
        // Render + begin generation. Shared by the constructor; kept separate so
        // finish() can be reasoned about independently.
        void emit_diff_frames(const std::vector<common_chat_msg_diff> & diffs,
                              const std::function<bool(const std::string &)> & on_frame);

        XenonEngine & engine_;
        std::unique_ptr<GenSession> gen_;
        std::unique_ptr<common_chat_session> chat_;
        common_chat_msg prev_msg_;
        std::vector<std::string> tool_ids_;
        json meta_;                 // {id, object, created, model} shared by every frame
        bool role_sent_ = false;
        bool gen_started_ = false;
        bool done_ = false;
        bool cancelled_ = false;
    };

    // Introspection.
    json props() const;
    json health();
    json metrics_json();
    std::string chat_template() const;
    bool has_chat_template() const;

    bool is_busy() const { return busy_.load(); }
    const EngineConfig & config() const { return cfg_; }

private:
    // Real generate_step body; the public wrapper finalizes usage timing.
    bool step_once(GenSession & s, const DeltaCallback & on_delta);
    // Freeze session-wall prefill/decode rates into usage. Idempotent; called
    // by the generate_step wrapper once the session reaches DONE.
    void finalize_usage_timing(GenSession & s);

    EngineConfig cfg_;
    llama_model * model_ = nullptr;
    llama_context * ctx_ = nullptr;
    const llama_vocab * vocab_ = nullptr;
    bool loaded_ = false;

    // llama-common chat template engine, built in load() when the model ships a
    // template. Null (chat unavailable) otherwise. Freed before model_ in unload().
    common_chat_templates_ptr tmpls_;

    mutable std::mutex api_mtx_;
    std::atomic<bool> busy_{false};

    std::map<std::string, BranchInfo> branches_;
    std::map<uint64_t, std::string> lru_index_;    // tick -> name (LRU eviction order)
    uint64_t lru_tick_ = 0;
    std::vector<llama_seq_id> free_seqs_;
    llama_seq_id next_branch_seq_ = 1;
    int64_t active_reserved_ = 0;          // pool positions reserved by the live session
    std::string active_branch_;            // branch the live session holds ("" = none)
    static constexpr llama_seq_id kEphemeralGenSeq = 254;
    static constexpr llama_seq_id kEphemeralEmbedSeq = 255;
    static constexpr llama_seq_id kMaxBranchSeq = 250;

    // metrics
    std::atomic<int64_t> requests_total_{0};
    std::atomic<int64_t> prompt_tokens_total_{0};
    std::atomic<int64_t> generated_tokens_total_{0};
    std::atomic<int64_t> queue_rejects_total_{0};
    std::atomic<int64_t> branch_evictions_total_{0};
    std::atomic<int64_t> branch_restorations_total_{0};
    std::atomic<int64_t> state_bytes_saved_{0};
    std::atomic<int64_t> embed_requests_total_{0};
    std::atomic<int64_t> embed_tokens_total_{0};
    double last_prefill_t_s_ = 0.0;
    double last_decode_t_s_ = 0.0;
    std::chrono::steady_clock::time_point started_;

    // internals (caller holds the mutex)
    int64_t positions_used_locked() const;
    void ensure_room_locked(int64_t needed);
    BranchInfo & branch_ref_locked(const std::string & name, bool create);
    void evict_branch_locked(const std::string & name);
    void restore_branch_locked(BranchInfo & b);
    void touch_branch_locked(const std::string & name, BranchInfo & b);
    std::vector<llama_token> tokenize_locked(const std::string & text, bool add_special, bool parse_special);
    llama_sampler * build_sampler_locked(const GenerateRequest & req);
    int64_t pool_positions_locked() const { return cfg_.pool_positions; }
    double now() const;
    void log(const std::string & msg) const;

    static std::string sanitize_for_file(const std::string & name);
};

} // namespace xenon
