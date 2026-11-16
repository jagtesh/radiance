# Optional Krea realism: deployed and verified

The Realism LoRA darkened the tested Krea output. Lowering its strength from 0.8 to 0.3 brightened all eight matched prompt/seed cases; omitting it brightened all eight further. This supports making that aesthetic optional.

| Realism strength | Average sRGB luma | Relative change from 0.8 |
|---|---:|---:|
| 0.8 | 0.48815 | baseline |
| 0.3 | 0.50934 | +4.34% |
| Off | 0.52483 | +7.51% |

The sweep rendered 24 images: two daylight prompts, four seeds each, three strengths. Style 1.3 and Identity Edit V2 1.0 remained fixed. Whole-image brightness includes composition changes; two prompts do not establish universal behavior. Fine texture energy decreased, but this is not an independent measurement of grain.

## Production behavior

- `model: "krea2"`: the default generation profile now omits Realism.
- `model: "krea2-realism"`: opt into Realism at 0.3, using the same worker. Alternatively, use `model: "krea2", lora_profile: "realism"`.
- Skye and Anygles retain their distinct existing stacks. Edit/base/darkbrush profiles remain unchanged.
- MCP advertises the preset in its model enum and explains the default and opt-in in the `generate_image` tool description; no discovery call is required.

The manager configuration check and existing profile pipeline test passed. Configuration was reloaded, and only Krea was restarted. Both live requests (default and optional preset) reproduced their explicit-stack sweep PNGs byte for byte. The native cached-delta inference implementation was unchanged.

See [live receipts](evidence/2026-11-16/krea-realism-sweep/deployment/results.json), [MCP schema](evidence/2026-11-16/krea-realism-sweep/deployment/mcp-tools.json), and the [original Sol analysis](evidence/2026-11-16/krea-realism-sweep/REPORT.md). The original analysis describes the pre-deployment state; this report records the final implementation.

![Paired brightness results](evidence/2026-11-16/krea-realism-sweep/paired-brightness.png)

[Window contact sheet](evidence/2026-11-16/krea-realism-sweep/window_portrait-contact.png) · [Garden contact sheet](evidence/2026-11-16/krea-realism-sweep/garden_portrait-contact.png)

All planned renders and rejected preflight receipts are retained. Sixteen sampler/schema preflight rejections occurred before inference and are separate from the 24 successful planned images. Temporary sweep files were removed after archival; production assets and unrelated working-tree files were preserved.
