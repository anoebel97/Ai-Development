# Weight Stages

Base setup (all stages): checkpoint `waiIllustriousSDXL_v170.safetensors`, sampler `dpmpp_2m` / `karras`, 32 steps, CFG 5, seed `12412412412`, negative prompt empty.

## Pattern

- The strength range is always twice the denoise range (1:2 width ratio).
- Low prompts start at 0.65 denoise and run to 0.85. The same prompts split at 0.75 denoise and continue in the next stage.
- Mid-range prompts (1t) start at 0.7 denoise and split at 0.85.
- 5t Immobile starts at 0.75 denoise and runs to 0.9.
- Three rows intentionally deviate from the pattern: 1t SSBBW hyper (0.7–0.85 / 0.8–1.0), 5t SSBBW huge belly immobile (0.85–0.9 / 0.8–1.0), and 50t Immobile (0.7–0.8 / 0.68–1.0).

| Weight range | LoRA | Prompts | Denoise | LoRA Strength |
| --- | --- | --- | --- | --- |
| 50-150kg | `post_vore_and_weight_gain_illustrious_3304041_epoch_10` | `weight gain, fat`<br>`weight gain, obese` | 0.65–0.85 | 0.6–1.0 |
| 50-150kg | `ReFat iLL v2-2` | `WeightChubby, chubby, plump` | 0.65–0.85 | 0.6–1.0 |
| 50-150kg | `obese-illustriousxl-lora-nochekaiser` | `obese, fat, fat rolls, big belly`<br>`obese, fat rolls, big belly, thick arms, thick thighs, belly`<br>`obese, fat rolls, big belly, thick arms, thick thighs, belly, massive body` | 0.65–0.75 | 0.6–0.8 |
| 150-300kg | `obese-illustriousxl-lora-nochekaiser` | `obese, fat, fat rolls, big belly`<br>`obese, fat rolls, big belly, thick arms, thick thighs, belly`<br>`obese, fat rolls, big belly, thick arms, thick thighs, belly, massive body` | 0.75–0.85 | 0.8–1.0 |
| 150-300kg | `post_vore_and_weight_gain_illustrious_3304041_epoch_10` | `weight gain, hyper obese`<br>`weight gain, immobile, hyper obese` | 0.75–0.85 | 0.8–1.0 |
| 150-300kg | `ReFat iLL v2-2` | `WeightObese, fat, obese, big belly` | 0.65–0.75 | 0.6–0.8 |
| 150-300kg | `ReFat iLL v2-2` | `WeightChubby, chubby, plump` | 0.85–0.9 | 1.0–1.1 |
| 150-300kg | `SSBBW_-_Illustrious` | `ssbbw, obese`<br>`ssbbw, obese, fat` | 0.65–0.75 | 0.6–0.8 |
| 300-500kg | `ReFat iLL v2-2` | `WeightObese, fat, obese, big belly` | 0.75–0.85 | 0.8–1.0 |
| 300-500kg | `SSBBW_-_Illustrious` | `ssbbw, obese`<br>`ssbbw, obese, fat` | 0.75–0.85 | 0.8–1.0 |
| 300-500kg | `SSBBW_-_Illustrious` | `ssbbw, hyper obese, fat rolls`<br>`ssbbw, hyper obese, huge belly, fat rolls` | 0.65–0.75 | 0.6–0.8 |
| 500kg-1t | `ReFat iLL v2-2` | `WeightObese, fat, obese, big belly` | 0.85–0.9 | 1.0–1.1 |
| 500kg-1t | `ReFat iLL v2-2` | `WeightImmobile, hyper fat, hyper obese, huge bloated belly, immobile` | 0.7–0.85 | 0.7–1.0 |
| 500kg-1t | `SSBBW_-_Illustrious` | `ssbbw, hyper obese, fat rolls`<br>`ssbbw, hyper obese, huge belly, fat rolls` | 0.7–0.85 | 0.8–1.0 |
| 1t-5t | `ReFat iLL v2-2` | `WeightImmobile, hyper fat, hyper obese, huge bloated belly, immobile` | 0.85–0.9 | 1.0–1.1 |
| 1t-5t | `SSBBW_-_Illustrious` | `ssbbw, hyper obese, huge belly, immobile` | 0.85–0.9 | 0.8–1.0 |
| 1t-5t | `Immobile_USSBBW_Concept_Lora_for_Illustrious-XL` | `hyper obese, ussbbw` | 0.75–0.9 | 0.7–1.0 |
| 5t-50t | `Immobile_USSBBW_Concept_Lora_for_Illustrious-XL` | `hyper obese, ussbbw, feeding, immobile`<br>`hyper obese, ussbbw, immobile, feeding tube, blob` | 0.7–0.8 | 0.68–1.0 |
