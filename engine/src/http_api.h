// xenon-engine HTTP API (internal service surface for the xenon front).
//
// The front (xenon, Python) is the only public face; this API stays private
// and minimal, in the spirit of halogen's flash-engine split:
//
//   GET    /health            liveness + KV pool + branch + metrics state
//   GET    /props             model properties incl. the chat template string
//   GET    /metrics           counters and last-throughput figures
//   POST   /generate          {"prompt"|"tokens", sampling..., "branch"?,
//                              "stream"?}  -> SSE deltas or one JSON body
//   POST   /embed             {"input": [str,...], "add_special"?} -> vectors
//   POST   /grammar           {"schema": {...}} -> {"grammar": "<GBNF>"}
//   POST   /branch/save       {"branch"} -> state persisted to the disk tier
//   POST   /branch/load       {"branch"} -> state restored (evicting LRU as needed)
//   DELETE /branch            {"branch", "save"?} -> drop residency (+optional save)
//
// Errors: {"error": {"message": ..., "type": ..., "code": ...}} with
// 400 (bad request), 404, 500 (engine error), 503 (busy / pool pressure).

#pragma once

#include "engine.h"

#include <atomic>
#include <string>

namespace xenon {

// Blocks until stop_flag is set or the server fails to start (returns false).
bool run_http_server(XenonEngine & engine, const std::string & host, int port,
                     std::atomic<bool> & stop_flag, bool verbose);

} // namespace xenon
