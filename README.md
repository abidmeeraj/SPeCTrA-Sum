# SPeCTrA-Sum

Official implementation of **Towards Visually Grounded Multimodal Summarization via Cross-Modal Transformer and Gated Attention** (ACL 2026 Findings).

SPeCTrA-Sum extends LLaVA-OneVision with a deep visual processing stack (Sampler Perceiver, DVP, gated cross-modal attention) and optional multimodal losses (VarDPP image selection, global alignment) for visually grounded article summarization from text and multiple images.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{ali2026towards,
  title={Towards Visually Grounded Multimodal Summarization via Cross-Modal Transformer and Gated Attention},
  author={Ali, Abid and Molla, Diego and Naseem, Usman},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2026},
  pages={29032--29047},
  year={2026}
}
```

See also [`CITATION.cff`](CITATION.cff) for machine-readable metadata.

## Requirements

- Linux (recommended) with NVIDIA GPU
- Python 3.12
- CUDA 12.x compatible with PyTorch 2.6
- ~80 GB+ GPU VRAM for 7B model training with QLoRA (more for full fine-tuning or DVP variants)

## Installation

```bash
git clone https://github.com/abidmeeraj/SPeCTrA-Sum.git
cd SPeCTrA-Sum

bash setup_environment.sh
source activate_env.sh
```

Non-interactive install:

```bash
bash setup_environment.sh --yes
```

## Download pretrained models

```bash
python download_model.py llava-hf/llava-onevision-qwen2-7b-ov-hf
python download_model.py google/siglip-so400m-patch14-384   # if VarDPP loss is enabled
```

Models are cached under `~/.cache/huggingface` by default (see `cache` in `configs/image_text_config.json`).

## Data preparation

This repository does not ship data. See [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for CSV and LMDB requirements, then update paths in `configs/image_text_config.json`.

## Training

```bash
bash scripts/train_image_text.sh
```

Multi-GPU:

```bash
NUM_GPUS=2 bash scripts/train_image_text.sh
```

Direct entry point:

```bash
python src/train/train_onevision.py --config configs/image_text_config.json
```

### Paper optimal hyperparameters

[`configs/optimal_config.json`](configs/optimal_config.json) contains the hyperparameters reported in the ACL 2026 paper (MM-DVP with multimodal loss: VarDPP + global alignment). Use it for reproduction:

```bash
python src/train/train_onevision.py --config configs/optimal_config.json
# or:
CONFIG_PATH=configs/optimal_config.json bash scripts/train_image_text.sh
```

### Model variants

Edit `configs/image_text_config.json` to try other ablations:

| Variant | Key settings |
|---------|----------------|
| Baseline (OV) | `flamingo.use_dvp: false`, `loss.type: causal_lm` |
| Resampler | `use_dvp: false`, flamingo enabled |
| DVP | `use_dvp: true` |
| + Multimodal loss | `loss.type: multimodal_summarization`, enable `vardpp` / `global_alignment` |

## Inference

```bash
bash scripts/run_inference.sh
python src/onevision_inference.py --config configs/image_text_config.json
```

Set `inference.checkpoint_selection` and `inference.csv_output_path` in the config.

## Configuration

| File | Purpose |
|------|---------|
| `configs/image_text_config.json` | Default training, inference, data, model, and loss settings |
| `configs/optimal_config.json` | Paper-reported optimal hyperparameters (MM-DVP + multimodal loss) |
| `configs/prompts_config.json` | Prompt templates |

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Please cite the paper if you use this software ([NOTICE](NOTICE)).

## Acknowledgments

Built on [LLaVA-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf).
