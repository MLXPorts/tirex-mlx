# xLSTM for Apple Silicon (MLX)

High-performance xLSTM inference on Apple Silicon using MLX and Metal shaders.

## Quick Start

```python
from xlstm_metal import xLSTMRunner
from transformers import AutoTokenizer

# Load model (local directory)
runner = xLSTMRunner("xlstm_7b_model")

# Or download from HuggingFace Hub
runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("xlstm_7b_model")

# Generate text
prompt = "The future of AI is"
inputs = tokenizer(prompt, return_tensors="np")
input_ids = inputs["input_ids"][0].tolist()

output_ids = runner.generate(input_ids, max_tokens=50)
text = tokenizer.decode(output_ids, skip_special_tokens=True)
print(text)
```

## Installation

```bash
# Install from source
git clone https://github.com/yourusername/xLSTM.git
cd xLSTM
pip install -e .

# Install dependencies
pip install mlx transformers huggingface_hub
```

## API Reference

### `xLSTMRunner`

Main interface for loading and running xLSTM models.

#### Methods

**`__init__(model_path: str)`**

Load model from local directory.

```python
runner = xLSTMRunner("./xlstm_7b_model")
```

**`from_pretrained(model_id: str, cache_dir: Optional[str] = None, force_download: bool = False)`**

Load model from HuggingFace Hub or local directory.

```python
# Download from HuggingFace
runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")

# Custom cache location
runner = xLSTMRunner.from_pretrained(
    "NX-AI/xLSTM-7b",
    cache_dir="./my_cache"
)

# Force re-download
runner = xLSTMRunner.from_pretrained(
    "NX-AI/xLSTM-7b",
    force_download=True
)
```

**`generate(prompt_ids: List[int], max_tokens: int = 100, temperature: float = 1.0, top_k: Optional[int] = None, top_p: Optional[float] = None, stop_tokens: Optional[List[int]] = None) -> List[int]`**

Generate tokens autoregressively.

```python
output_ids = runner.generate(
    prompt_ids=[1, 2, 3],
    max_tokens=50,
    temperature=0.8,
    top_p=0.9
)
```

**`reset_state()`**

Reset internal state for stateful generation.

```python
runner.reset_state()
```

**`get_model_info() -> dict`**

Get model configuration and structure information.

```python
info = runner.get_model_info()
print(f"Model has {info['num_blocks']} blocks")
print(f"Embedding dim: {info['embedding_dim']}")
```

## Features

- ✅ **Config-driven**: Automatically loads model config from `config.json`
- ✅ **HuggingFace integration**: Download models directly from the Hub
- ✅ **Any model size**: Works with 3B, 7B, 70B, or any xLSTM variant
- ✅ **Metal acceleration**: Optimized Metal shaders for Apple Silicon
- ✅ **Stateful generation**: Efficient token-by-token generation
- ✅ **Transformers API**: Matches PyTorch transformers interface

## Architecture

This implementation uses:
- **MLX**: Apple's ML framework for Metal GPU acceleration
- **MAD Wiring**: Modular architecture design pattern
- **Metal Kernels**: Custom chunkwise parallel and recurrent mLSTM kernels
- **Safetensors**: Fast weight loading from HuggingFace format

## Supported Models

Works with any xLSTM model that follows the canonical architecture:
- xLSTM-3B
- xLSTM-7B
- xLSTM-70B
- Custom xLSTM variants

## Performance

Optimized for Apple Silicon with:
- Metal shader compilation for mLSTM operations
- Chunkwise parallel processing for long sequences
- Recurrent processing for short sequences (S < chunk_size)
- Efficient state management for autoregressive generation

## Examples

See `examples/` directory for more examples:
- `quickstart.py` - Basic usage
- `test_config_driven_runner.py` - Full test suite

## Comparison to PyTorch

**PyTorch transformers:**
```python
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("NX-AI/xLSTM-7b")
```

**xLSTM MLX (this):**
```python
from xlstm_metal import xLSTMRunner
runner = xLSTMRunner.from_pretrained("NX-AI/xLSTM-7b")
```

Same API, native Apple Silicon acceleration!

## Development

Project structure:
```
xlstm_metal/
├── __init__.py           # Main exports
├── README.md             # This file
├── inference/
│   └── generate.py       # xLSTMRunner implementation
├── blocks/
│   └── mlstm_mlx/       # mLSTM block implementations
├── wiring/
│   └── mlx/             # MAD wiring for MLX
└── utils/
    ├── config_loader.py  # Config loading utilities
    └── safetensors_loader.py  # Weight loading
```

## License

[Your license here]

## Citation

If you use this implementation, please cite:
```
[Citation info]
```
