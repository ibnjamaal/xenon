"""openhalogen — an open-source, multi-model, OpenAI-compatible inference server.

Built on standard GGUF models and open engines (llama.cpp), with an optional
bridge to the halogen NPU engine for AMD Strix Halo NPU side models. Every
registered model — main LLM included — lazy-loads on first use and evicts by
LRU, the way halogen lazy-loads its NPU models.
"""

__version__ = "0.1.0"
