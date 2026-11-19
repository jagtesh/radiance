/* gen/lora_conf.h -- lora.conf: each image model's LoRAs and its named stacks (profiles).
 *
 * The file follows radiance.conf's rules ([section] headers, `name = value`, comments after # or ;
 * at a line's start or after whitespace), one pair of section kinds a model:
 *
 *   [MODEL]              the served model's LoRAs, `NAME = FILE`: a file name alone is in the
 *   NAME = FILE          model's lora-dir, a path with a '/' is relative to lora.conf (or absolute)
 *
 *   [MODEL:PROFILE]      a named stack, `LORA = strength`, LORA one of [MODEL]'s; strengths finite,
 *   LORA = STRENGTH      nonzero, within [-16, 16]; at most 15 a stack and 32 stacks a model
 *
 * A LoRA belongs to the model it was trained for, so names are a model's own: two models may each
 * have a `skye`. radiance.conf names the file with `lora-conf`; radiance manager reads it too, to
 * publish one route per profile (manager/src/routes_file.rs).
 */
#pragma once
#include "lora_profiles.h"

#include <string>

namespace rad::gen {

/* `model`'s LoRAs (files resolved: a bare name under `lora_dir`) and stacks from the lora.conf at
 * `path`, after checking the whole file's form. A model the file does not mention has none. Throws
 * std::runtime_error naming the line. */
LoraSet load_lora_conf(const std::string& path, const std::string& model, const std::string& lora_dir);

}  /* namespace rad::gen */
