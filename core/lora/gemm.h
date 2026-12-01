/* lora/gemm.h -- krea2_lora_gemm: a generator's low-rank adapters through the tuned GEMM rows.
 *
 * The runtime-LoRA ops (lora_shrink / lora_expand_mm) exist for text models, whose step batches
 * rows of different adapters, must give a row the same bytes in any batch and is replayed from a
 * recording: none of the general GEMM rows can choose a weight per row. A generator's pass has one
 * adapter stack in every row and is never recorded, so there its adapters are two ordinary GEMMs:
 *
 *   t = x A^T    gemm_nt_q at fp8a8 over the site's own e4m3 activation and its per-(row, 128)
 *                scales, A [Rp, K] as e4m3 with a bf16 scale per 128 x 128 tile (Rp = R rounded
 *                up to 128), into bf16 t;
 *   z = t B^T    gemm_nt at bf16, B [N, Rp] with the per-row scale folded in (block-diagonal on a
 *                fused weight: each part's rows read only its module's ranks);
 *   y += z       add.
 *
 * TUNED FOR KREA2: its trunk GEMMs are gemm_nt_q at mxfp4a8 over e4m3 activations scaled per
 * (row, 128) into a bf16 [rows, N] output, which is what the fp8 row reads. On its rotated int8
 * containers (gemm_nt_q at i8a8h over int8 codes of the rotated activation scaled per (row,
 * group)) the shrink is instead that GEMM declared again at N = Rp, A (already in the weight's
 * fwht128 basis) stored as int8 at the weight's own grid (int8.h), and the expand and add as
 * above. A site that is not
 * keeps the exact ops, and another model's adapters (Qwen, MOSS) may want another layout -- name
 * such a path for its model, behind the same --lora-fast. Not libref's answer (A rounded to block
 * fp8, t to bf16, another summation order): --lora-fast off is.
 */
#pragma once
#include "lora.h"
#include "config.h"

#include <string>
#include <vector>

namespace rad {
class Builder;
namespace lora {

/* Does every GEMM of pool `p` among `sites` fit krea2_lora_gemm? `why` says what does not. */
bool krea2_lora_gemm_fits(Builder& b, const LoraConfig& cfg, const std::vector<Site>& sites,
                          int32_t pool, std::string* why);

/* The pool's three ops (rows a launch at most `rows`) and its slot buffers; LoraPool::gemm set.
 * False with `why` and nothing usable declared when a row or a stored form does not fit. */
bool krea2_lora_gemm_declare(Builder& b, LoraPool* lp, int64_t rows, std::string* why);

/* The same at rotated int8 sites: does every GEMM of pool `p` fit (lora::i8_site, one group)?
 * `gemm` gets one of them, whose weights the stored A takes after. */
bool krea2_lora_gemm_i8_fits(Builder& b, const LoraConfig& cfg, const std::vector<Site>& sites,
                             int32_t pool, uint32_t* gemm, std::string* why);
bool krea2_lora_gemm_i8_declare(Builder& b, LoraPool* lp, uint32_t gemm, int64_t rows, std::string* why);

/* One pool's packed adapter as the slot holds it, on the host (thread-safe; run pools in
 * parallel): A as block fp8 through the shrink's relayout, its scales, B times its row scale. */
int krea2_lora_gemm_pack(const Program& P, const LoraPool& lp, const PackedSite& ps,
                         std::vector<uint8_t> out[3], std::string* err);
/* What krea2_lora_gemm_pack made into `slot`, on `stream`; `in` must live until the stream syncs. */
int krea2_lora_gemm_upload(const Program& P, const LoraPool& lp, const std::vector<uint8_t> in[3], int slot,
                           RadStream stream, std::string* err);

}  /* namespace lora */
}  /* namespace rad */
