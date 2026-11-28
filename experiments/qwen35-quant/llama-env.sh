# Source before running /opt/llama.cpp/build/bin/*: its HIP libraries live in ROCm 10's lib directory.
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
LLAMA=/opt/llama.cpp/build/bin
