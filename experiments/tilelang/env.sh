# Source this: the tilelang venv lives outside the tree (/opt/tilelang/venv, 13 GB with ROCm torch).
# shim/ holds libamdhip64.so -> torch's bundled copy, so tilelang and torch share one HIP runtime.
export ROCM_PATH=/opt/rocm/core-10.0
export PATH=/opt/rocm/core-10.0/bin:/opt/rocm/core-10.0/lib/llvm/bin:$PATH
export LD_LIBRARY_PATH=/opt/tilelang/shim${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
TLPY=/opt/tilelang/venv/bin/python
