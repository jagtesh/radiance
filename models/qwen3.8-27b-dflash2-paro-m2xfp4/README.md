# Downloaded Qwen alternative

`Qwen3.8-27B-DFLASH2-PARO-M2XFP4.rad` is downloaded locally (19.64 GiB).
Its complete SHA-256 matches the publisher's LFS checksum. The updated engine's
metadata reader opens it successfully and reports a 262144-token training context.

[download.json](download.json) records the immutable repository revision, size,
checksum and verification time. [container-metadata.txt](container-metadata.txt)
is the read-only container inspection; [README.upstream.md](README.upstream.md)
is the matching upstream model card.

A `radiance-qwen3.8` entry (alias `qwen3.8-27b`) is configured in llama-swap,
awaiting an authorized reload. It runs alone on the GPU. The checkpoint has not
been loaded or GPU validated. Existing services and model selection were left unchanged. The `.rad`
file and resumable `.part` transfer files stay outside Git.
