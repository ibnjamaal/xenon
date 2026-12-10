// xenon-engine entry point: CLI -> EngineConfig -> load -> serve -> graceful stop.

#include "engine.h"
#include "http_api.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

std::atomic<bool> g_stop{false};

void on_signal(int) { g_stop = true; }

void usage(const char * argv0) {
    std::fprintf(stderr,
        "xenon-engine — the open inference engine behind xenon\n"
        "usage: %s --model PATH.gguf [options]\n"
        "\n"
        "  --model PATH            GGUF file to serve (required)\n"
        "  --model-id ID           name advertised in /props (default: file basename)\n"
        "  --host HOST             bind address (default 127.0.0.1)\n"
        "  --port PORT             port (default 8730)\n"
        "  --pool N                KV pool positions (default 32768)\n"
        "  --batch N               logical max batch (default 2048)\n"
        "  --ubatch N              physical max batch (default 512)\n"
        "  --threads N             decode threads (0 = auto)\n"
        "  --threads-batch N       batch threads (0 = auto)\n"
        "  --n-gpu-layers N        GPU offload; negative = all layers (default -1)\n"
        "  --cache-type-k T        f16|bf16|q8_0|q4_0 (default f16)\n"
        "  --cache-type-v T        f16|bf16|q8_0|q4_0 (default f16)\n"
        "  --state-dir DIR         disk tier for branch KV state (default off)\n"
        "  --branch-max N          LRU cap on resident branches (default 8; 0 = unlimited)\n"
        "  --queue-timeout SECS    batch-1 queue wait before 503 (default 3600)\n"
        "  --max-tokens-cap N      server-side ceiling on n_predict (default 65536)\n"
        "  --extract-embeddings    enable embedding extraction for this engine\n"
        "  --pooling T             auto|none|mean|cls|last|rank (default auto)\n"
        "  --seed N                default sampler seed (0 = random per request)\n"
        "  --verbose               per-request logging\n"
        "\nThe engine is a private service for the xenon front; it does not\n"
        "render chat templates or parse tool calls (the front owns those).\n",
        argv0);
}

bool require_value(int argc, char ** argv, int i, const char * name, std::string & out) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "xenon-engine: %s needs a value\n", name);
        return false;
    }
    out = argv[i + 1];
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    xenon::EngineConfig cfg;
    std::string model;
    bool extract_embeddings = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](std::string & out) { return require_value(argc, argv, i, a.c_str(), out); };
        std::string v;
        if (a == "--model") { if (!next(v)) return 2; model = v; ++i; }
        else if (a == "--model-id") { if (!next(v)) return 2; cfg.model_id = v; ++i; }
        else if (a == "--host") { if (!next(v)) return 2; cfg.host = v; ++i; }
        else if (a == "--port") { if (!next(v)) return 2; cfg.port = std::atoi(v.c_str()); ++i; }
        else if (a == "--pool") { if (!next(v)) return 2; cfg.pool_positions = std::atoi(v.c_str()); ++i; }
        else if (a == "--batch") { if (!next(v)) return 2; cfg.n_batch = std::atoi(v.c_str()); ++i; }
        else if (a == "--ubatch") { if (!next(v)) return 2; cfg.n_ubatch = std::atoi(v.c_str()); ++i; }
        else if (a == "--threads") { if (!next(v)) return 2; cfg.n_threads = std::atoi(v.c_str()); ++i; }
        else if (a == "--threads-batch") { if (!next(v)) return 2; cfg.n_threads_batch = std::atoi(v.c_str()); ++i; }
        else if (a == "--n-gpu-layers") { if (!next(v)) return 2; cfg.n_gpu_layers = std::atoi(v.c_str()); ++i; }
        else if (a == "--cache-type-k") { if (!next(v)) return 2; cfg.cache_type_k = v; ++i; }
        else if (a == "--cache-type-v") { if (!next(v)) return 2; cfg.cache_type_v = v; ++i; }
        else if (a == "--state-dir") { if (!next(v)) return 2; cfg.state_dir = v; ++i; }
        else if (a == "--branch-max") { if (!next(v)) return 2; cfg.branch_max = std::atoi(v.c_str()); ++i; }
        else if (a == "--queue-timeout") { if (!next(v)) return 2; cfg.queue_timeout_s = std::atof(v.c_str()); ++i; }
        else if (a == "--max-tokens-cap") { if (!next(v)) return 2; cfg.max_tokens_cap = std::atoi(v.c_str()); ++i; }
        else if (a == "--extract-embeddings") { extract_embeddings = true; }
        else if (a == "--pooling") { if (!next(v)) return 2; cfg.pooling = v; ++i; }
        else if (a == "--seed") { if (!next(v)) return 2; cfg.default_seed = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)); ++i; }
        else if (a == "--verbose") { verbose = true; }
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else if (a == "--version") { std::printf("xenon-engine 0.2.0\n"); return 0; }
        else { std::fprintf(stderr, "xenon-engine: unknown argument %s\n", a.c_str()); usage(argv[0]); return 2; }
    }

    if (model.empty()) {
        std::fprintf(stderr, "xenon-engine: --model is required\n");
        usage(argv[0]);
        return 2;
    }
    cfg.model_path = model;
    cfg.extract_embeddings = extract_embeddings;
    cfg.verbose = verbose;
    if (cfg.model_id == "xenon" && model.find('/') != std::string::npos) {
        // default model-id = file basename without extension
        const std::string base = model.substr(model.find_last_of('/') + 1);
        const size_t dot = base.find_last_of('.');
        cfg.model_id = (dot == std::string::npos) ? base : base.substr(0, dot);
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    xenon::XenonEngine engine(cfg);
    try {
        engine.load();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "xenon-engine: load failed: %s\n", e.what());
        return 1;
    }

    const bool ok = xenon::run_http_server(engine, cfg.host, cfg.port, g_stop, verbose);

    std::fprintf(stderr, "[xenon-engine] shutting down: saving branch state\n");
    engine.save_all_branches();
    engine.unload();
    std::fprintf(stderr, "[xenon-engine] stopped\n");
    return ok ? 0 : 1;
}
