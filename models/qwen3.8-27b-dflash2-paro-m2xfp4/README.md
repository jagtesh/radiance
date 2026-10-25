# Retired Qwen alternative

The `.rad` archive was deleted on 2026-10-25 at the user's request to make
space for the Glimmer replacement. The download provenance and inspection below
are retained as historical records. The catalog entry has not been reloaded or
removed by this deletion; it must not be selected while its weights are absent.

`Qwen3.8-27B-DFLASH2-PARO-M2XFP4.rad` was downloaded locally (19.64 GiB).
Its complete SHA-256 matches the publisher's LFS checksum. The updated engine's
metadata reader opens it successfully and reports a 262144-token training context.

[download.json](download.json) records the immutable repository revision, size,
checksum and verification time. [container-metadata.txt](container-metadata.txt)
is the read-only container inspection; [README.upstream.md](README.upstream.md)
is the matching upstream model card.

A `radiance-qwen3.8` entry (alias `qwen3.8-27b`) is active in llama-swap
after the authorized 2026-10-25 catalog reload. It runs alone on the GPU. The checkpoint has not
been loaded or GPU validated. The catalog reload retired the previously resident backends; this checkpoint
loads only when selected. The `.rad`
file and resumable `.part` transfer files stay outside Git.
