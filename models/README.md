# SFT Trained LoRA Adapters (`models/`)

All LoRA adapter weights (`*.safetensors`) are stored via **Git LFS** (`~826 MB` total across the 3 uploaded models). Base model tokenizers (`tokenizer.json`) are intentionally omitted to keep repository LFS usage well under 1 GB — load the exact matching tokenizer directly from Hugging Face via `AutoTokenizer.from_pretrained(base_model_id)`.

| Directory | Base Checkpoint | Training Data | Precision / Config | 40-doc 8K Val BPB (PPL) | 40-doc 8K Prospective BPB (`Mar–Oct 2026`) | Adapter Size |
|---|---|---|---|---:|---:|---:|
| `sft_qwen35_9b_base_v2/best_adapter` | `Qwen/Qwen3.5-9B-Base` | 100% v2 (`4,741` docs, `15.9M` Trump tokens, 1 epoch, step 450/454) | 4-bit QLoRA (`r=32, alpha=64`) + BF16 Liger Fused CE + recency weighting | **`0.72474`** (`8.03`) *(107-doc full val: `0.71511` / `7.85`)* | **`0.73055`** (`8.08`) | `330.3 MB` |
| `sft_qwen35_4b_v1/final_adapter` | `Qwen/Qwen3.5-4B` | 100% v1 (1 epoch) | 4-bit QLoRA (`r=32, alpha=64`) | `0.74752` (`8.58`) | `0.75296` (`8.61`) | `247.8 MB` |
| `sft_qwen35_4b_base_v2_pilot/final_adapter` | `Qwen/Qwen3.5-4B-Base` | 20% v2 pilot (`90` steps, exact token-weighted grad-accum) | 4-bit QLoRA (`r=32, alpha=64`) + BF16 Liger Fused CE | `0.77185` (`9.20`) *(107-doc full val: `0.76386` / `9.04`)* | — | `247.8 MB` |

### `sft_qwen35_27b_v3/best_adapter` (best model, weights not uploaded yet)

Only the config, training history and scores are here so far. `adapter_model.safetensors` (`934 MB`) is still on the project's Google Drive, in `outputs/checkpoints/v3_sft_qwen35_27b/best_adapter`.

| Base Checkpoint | Training Data | Precision / Config | Training | 107-doc Val BPB (PPL) | 120-doc Prospective BPB (PPL) |
|---|---|---|---|---:|---:|
| `Qwen/Qwen3.5-27B` (post-trained; no 27B base model is public) | 100% v3_clean (1 epoch, step 450/452) | BF16 LoRA (`r=32, alpha=64`, 233M trainable parameters) + recency weighting, peak LR `1e-4` | A100 80 GB, 9.4 h, peak 63.4 GB, about 89 Colab units | **`0.6786`** (`7.07`) | **`0.6954`** (`7.30`) |

These scores use the SFT header and all documents, so do not compare them with the 40-doc columns above. On this protocol the 9B scores `0.7171` and `0.7345`. `training_summary.json` shows `0.6702` because it covers only the first 120 validation windows.

Each model folder also includes its exact `run_config.json`, `training_summary.json`, `adapter_config.json`, and `training_history.json` (for full epoch runs).

## Loading Example

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-9B-Base"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(
    base_model,
    "models/sft_qwen35_9b_base_v2/best_adapter",
)
model.eval()
```
