# DeepSeek V4 Flash: CPU generations and hardware value

Research date: 2026-11-09. Scope: single-user inference with the 284B DeepSeek V4 Flash Fractal checkpoint in llama-modchip. US/USD is the provisional purchasing market; useful UK quotes remain in GBP and are not converted or ranked against dollars. No hardware was purchased, services changed, or benchmarks run for this report.

## Recommendation

Yes, a server with sufficient RAM can be suitable, but memory channels, working kernels, and whole-system cost matter more than RAM capacity alone.

My provisional buying shortlist is:

1. **Lowest acquisition cost: EPYC 7002 Rome, such as 7402P, in a cheap complete eight-channel system.** AVX2 only. Prefer a tested CPU/board/RAM bundle over assembling around a bargain processor.
2. **Earliest Xeon generation I would actively shop for this workload: third-generation Xeon Scalable, Ice Lake-SP (2021).** Gold 6314U is an interesting single-socket candidate: AVX-512, 32 cores, eight DDR4-3200 channels. Gold 6338 is another SKU to investigate with a complete-system quote.
3. **Earliest EPYC with AVX-512: EPYC 9004 Genoa (2022).** A 9254 or 9354P with all twelve DDR5 channels populated is the stronger architectural option if the total price is affordable.
4. **EPYC 7003 Milan is a conditional middle option.** Buy when the complete bundle is close to Rome pricing or improved compute/prefill is demonstrated. It still has AVX2 and eight DDR4 channels; it does not bring Genoa's instruction set or bandwidth step.

These are candidates for a Pareto frontier, not demonstrated performance leaders. No matched DeepSeek measurements on these systems were found in this research. Their sustained decode, prompt processing, and tokens per dollar remain **pending / not tested**.

## Earliest generations: compatibility versus a sensible purchase

Bandwidth figures below are calculated theoretical maxima for one socket at the stated memory speed: channels × transfer rate × 8 bytes. They are decimal GB/s, exclude ECC overhead, and are not sustained bandwidth or token-rate predictions. SKU, motherboard, DIMM count, and BIOS can reduce the operating speed.

| Family | Approximate introduction | Vector support relevant here | Memory configuration | Peak GB/s | Buying interpretation |
|---|---:|---|---|---:|---|
| Xeon Scalable Skylake-SP, e.g. Gold 6138 | 2017 | AVX-512 | 6 × DDR4-2666 | 128.0 | Earliest mainstream Xeon Scalable AVX-512 option; consider only a very cheap complete server |
| Xeon Scalable Cascade Lake-SP | 2019 | AVX-512, VNNI | Up to 6 × DDR4-2933 | 140.8 | Incremental budget alternative; exact SKU matters |
| Xeon Scalable Ice Lake-SP, Gold 6314U | 2021 | AVX-512 | 8 × DDR4-3200 | 204.8 | Earliest strong Xeon shopping target in this report |
| Xeon Scalable Sapphire Rapids | 2023 | AVX-512, AMX | Up to 8 × DDR5-4800 | 307.2 | Consider competitively priced refurbished systems; AMX gains require actual kernel support |
| EPYC 7001 Naples | 2017 | AVX2 | Up to 8 × DDR4-2666 | 170.6 | Can be compatible with an appropriate build; older compute and NUMA topology make this a weak default purchase |
| EPYC 7002 Rome, e.g. 7402P | 2019 | AVX2 | 8 × DDR4-3200 | 204.8 | Earliest EPYC generation I would seriously shop for budget value |
| EPYC 7003 Milan, e.g. 7543P | 2021 | AVX2 | 8 × DDR4-3200 | 204.8 | Better compute/cache options, without a channel-bandwidth increase |
| EPYC 9004 Genoa, e.g. 9254 / 9354P | 2022 | AVX-512 | 12 × DDR5-4800 | 460.8 | First AVX-512 EPYC; strongest bandwidth candidate in this shortlist |

Sources: [Intel Gold 6138 datasheet](https://www.mouser.com/datasheet/2/638/96MPXE-2.0-27M36_Datasheet_20170920104557-1488061.pdf), [Intel 6314U specifications](https://www.intel.com/content/www/us/en/products/sku/212461/intel-xeon-gold-6314u-processor-48m-cache-2-30-ghz/specifications.html), [Intel fourth-generation product brief](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2023-09/4th-gen-xeon-revised-product-brief.pdf), [AMD Rome datasheet](https://www.amd.com/content/dam/amd/en/documents/products/epyc/amd-epyc-7002-series-datasheet.pdf), [AMD Milan specifications](https://ir.amd.com/news-events/press-releases/detail/993/amd-epyc-7003-series-cpus-set-new-standard-as-highest-performance-server-processor), and [AMD Genoa/Siena overview](https://www.amd.com/en/products/processors/server/epyc/4th-generation-9004-and-8004-series.html).

“First Xeon” above means mainstream Xeon Scalable, not historical Xeon Phi products. AVX-512 alone does not make an old six-channel Xeon faster than an eight-channel AVX2 EPYC. Conversely, Genoa's 2.25× theoretical bandwidth over Rome does not establish 2.25× DeepSeek throughput: dequantization, dense layers, cache behavior, attention, and kernel efficiency also matter.

Newer Xeon and EPYC generations may be better at an attractive price, but this report does not establish their used-market value. Check the exact SKU's instruction set; a broad Xeon brand name is insufficient.

## Price observations

These are advertised component prices observed through web pages on the research date, not confirmed checkout quotes. Some search/index snapshots were weeks old and displayed expired delivery dates. Availability, final destination, taxes, import fees, warranty, and vendor-lock status need reconfirmation. A CPU price is not a server price.

| Component | Displayed asking price | Condition / context | Source |
|---|---:|---|---|
| EPYC 7402P, 24 cores | $59.95 | Used; seller claims unlocked | [Core 4 Solutions listing](https://www.ebay.com/itm/176592424510) |
| EPYC 7543P, 32 cores | $747.63 | Used; listing claims unlocked | [Seller listing](https://www.ebay.com/itm/800674956909) |
| EPYC 9254, 24 cores | $1,530.00 | New; German seller; displayed shipping $47, import fees extra | [Seller listing](https://www.ebay.com/itm/298209169819) |
| EPYC 9354P, 32 cores | $1,942.00 | New; international seller; destination costs unconfirmed | [Seller listing](https://www.ebay.com/itm/335472356454) |
| Supermicro H13SSL-N-B SP5 motherboard | $864.50 | Manufacturer drop-ship; not proof of immediate stock | [Wiredzone catalogue](https://www.wiredzone.com/shop?order=list_price+asc&search=h13ssl-n) |
| Xeon Gold 6314U, 32 cores | £499.99 excluding VAT | Refurbished; £599.99 including VAT displayed | [EuroPC listing](https://www.europc.co.uk/intel-xeon-gold-6314u-processor-32-cores-48mb-cache-23ghz-164784.html) |
| Xeon Gold 6330, 28 cores | £550 excluding VAT | Refurbished comparison quote | [Bargain Hardware listing](https://www.bargainhardware.co.uk/intel-xeon-gold-6330-srkhm-2-00ghz-28-core-lga4189-205w-42mb-cpu) |

This is a narrow sample, not a comprehensive market minimum. In particular, the 7543P quote may be poor value relative to other Milan SKUs or bundles. No reliable, comparable set of delivered complete-system prices with fully populated RAM was established, so a dollar-denominated whole-server value ranking would be premature.

## What the cost comparisons actually show

**Rome versus Milan:** the quoted CPU premium is $687.68. Both platforms offer eight DDR4-3200 channels. Milan can improve compute and cache behavior, but that price premium cannot be justified by peak memory bandwidth. Prefer Rome at these particular CPU quotes unless Milan's complete bundle is much better or workload benchmarks justify it.

**Ice Lake SKU selection matters:** the 6314U supports DDR4-3200, whereas the 6330 supports DDR4-2933. That is 204.8 versus 187.7 GB/s theoretical bandwidth. At the two UK quotes above, the 6314U is £50.01 cheaper with more cores. This makes it a stronger single-socket candidate; it is 1S-only and cannot replace a dual-socket requirement. Use [Intel's 6330 specification](https://www.intel.com/content/www/us/en/products/sku/212458/intel-xeon-gold-6330-processor-42m-cache-2-00ghz/specifications.html), rather than retailer metadata, for the CPU's memory and power limits.

**Genoa 9254 versus 9354P:** with the same quoted $864.50 motherboard, CPU-plus-board subtotals are $2,394.50 and $2,806.50, respectively. Neither includes RAM, cooler, chassis, PSU, storage, freight, or taxes. The $412 premium is 17.2% at this partial-build level and a smaller percentage after common components are included. The 9354P has 32 rather than 24 cores; both offer twelve memory channels. It is worth testing for better prompt processing, but a 33.3% core increase is not a guaranteed decode speed increase. The 9254 remains a sensible lower-cost choice if decode is memory-limited.

For complete-system quotes, compare:

`purchase cost = CPU + board + all-channel RAM + cooling + PSU/chassis + storage + freight + tax`

`three-year cost = purchase cost + measured average wall kW × operating hours × electricity price`

Example sensitivity, not measured power: an additional 100 W operated continuously for three years costs $394.20 at an assumed $0.15/kWh; 150 W costs $591.30. At eight hours/day these become $131.40 and $197.10. CPU TDP is not wall power. Cheap older dual-socket servers can lose their purchase-price advantage through electricity, cooling, and noise.

A real Pareto leader has no alternative with both lower total cost and equal-or-better measured performance at the required quality. Maintain separate frontiers for sustained single-stream decode, prompt processing/TTFT, and concurrent throughput. Do not substitute peak GB/s, core counts, or CPU-only dollars for measured tokens per total-system dollar.

## RAM layout is part of the purchase

For the roughly 56.56 GiB Fractal checkpoint, 128 GB is a practical starting capacity target rather than a promise for every context/concurrency setting. Leave space for the OS, KV state, runtime buffers, and any ZFS ARC. More RAM does not automatically make decode faster.

| Platform | Sensible initial population | Larger option |
|---|---|---|
| Six-channel Xeon, one socket | 6 × 32 GB = 192 GB | Follow board population guide |
| Eight-channel Rome / Milan / Ice Lake | 8 × 16 GB = 128 GB | 8 × 32 GB = 256 GB |
| Twelve-channel Genoa | 12 × 16 GB = 192 GB | 12 × 32 GB = 384 GB |

Use supported ECC RDIMMs and normally one DIMM per channel initially. Eight DIMMs in a twelve-channel Genoa system populate only eight channels; at equal speed the simple channel-count ceiling falls by one third. Additional DIMMs can reduce memory clocks. Follow [AMD's Genoa population guide](https://docs.amd.com/v/u/en-US/amd-epyc-9004-ug-memory-population-recommendations) and the board manual.

Prefer one socket for straightforward latency tuning. Dual sockets add NUMA placement and interconnect costs and do not guarantee twice the speed. On used EPYC, establish whether the processor is vendor-locked, whether the board/BIOS supports the exact CPU, and whether it is a production part. P-suffix EPYC models are single-socket only. Include cooler, airflow, and board form-factor compatibility in any bundle comparison.

## Expected inference performance and alternative execution paths

The [llama-modchip publisher](https://github.com/synchopate/llama-modchip) advertises approximately 9.1–14.7 output tokens/s and about 44 prompt tokens/s for this DeepSeek checkpoint on a Ryzen 9955HX CPU setup. This is publisher evidence on that machine, not a verified Xeon/EPYC forecast. Its much higher figures for smaller 30B models must not be transferred to DeepSeek. At 44 prompt tokens/s, a cold 2,000-token prompt takes roughly 45 seconds to process and a 10,000-token prompt roughly 227 seconds, before output generation; caching and workload details can change this.

For every server above, actual DeepSeek tokens/s and TTFT are **pending / not tested**. AVX-512 and channel bandwidth justify choosing candidates to benchmark; they do not support a credible numerical server forecast yet.

CPU-resident execution is the directly documented path for this particular compressed artifact. The publisher's [hardware notes](https://github.com/synchopate/llama-modchip/blob/main/docs/HARDWARE_OPTIMIZATIONS.md) describe missing GPU shaders for its custom Fractal quantization. Do not assume ordinary GPU layer-offload flags will accelerate it. A GPU-compatible checkpoint/runtime is a separate option with a different memory requirement and quality/performance comparison. SSD-backed paging can make loading possible but is not a substitute for keeping active weights in RAM; no usable SSD-streaming speed is established here.

N-gram speculation benefits prompts whose continuations have useful matches. Measure its acceptance and fallback behavior on actual work. A DFlash2 model trained for a different target is not a drop-in DeepSeek drafter; target-specific compatibility must be established before pricing its expected acceleration into a purchase.

## Benchmark needed before choosing the actual value winner

Use identical checkpoint hashes, engine commits, quantization, quality settings, and sampling parameters. Run 2,000-, 5,000-, and 10,000-token prompts with up to 2,000 generated tokens, recording actual output length and EOS behavior. Repeat representative code, prose, and reasoning tasks rather than only highly repetitive n-gram fixtures.

Report cold and warm TTFT, prompt tokens/s, committed output tokens/s across the full continuation and intervals, peak RAM, actual memory frequency/channel population, wall energy, and speculation acceptance. Compare baseline and n-gram modes separately. Tune physical core count and NUMA policy; maximal thread count is not automatically optimal. Judge output quality separately if changing quantization, pruning, or model artifacts.

**Practical purchasing order:** obtain complete 128/256 GB Rome and Ice Lake quotes first; then price a fully populated 192/384 GB Genoa system. Benchmark or secure a returnable trial before paying a large Genoa premium solely for a predicted token rate. With the evidence available today, Rome is the budget candidate, Ice Lake the DDR4 AVX-512 candidate, and Genoa the higher-bandwidth AVX-512 candidate.
