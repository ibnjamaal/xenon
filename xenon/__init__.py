"""xenon — an open-source, multi-model, OpenAI-compatible inference server.

Built on standard GGUF models and xenon-engine — an own inference core (KV
pool, branch resume, disk tier) on llama.cpp's open kernels — with an
optional bridge to the halogen NPU engine for AMD Strix Halo NPU side
models. Every registered model — main LLM included — lazy-loads on first use
and evicts by LRU, the way halogen lazy-loads its NPU models.
"""

__version__ = "0.2.0"
