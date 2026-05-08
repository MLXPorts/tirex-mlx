# TiRex sLSTM MAD Block Design

## Overview

This document defines the **full blown** MLX implementation of TiRex sLSTM blocks for the MAD architecture. No wrappers, shims, proxies, or fallbacks - pure MLX with Metal kernels.

## Design Principles

1. **No Wrappers**: Direct MLX implementations, not PyTorch wrappers
2. **Strong Typing**: Use dataclasses for all configurations
3. **Metal Kernels**: Leverage MLX Metal for performance-critical operations
4. **MAD Native**: Designed for MAD wiring from the ground up
5. **No Try/Except**: Until we understand what's failing

## sLSTM vs mLSTM Comparison

### mLSTM (Matrix LSTM - xLSTM)
```
States: (C, n, m)
  C: Covariance matrix [B, NH, DHQK, DHV]
  n: Normalizer [B, NH, DHQK]
  m: Running max [B, NH]

Gates: i, f (input, forget) - scalar per head
Projections: Q, K, V (like attention)

Recurrence:
  m_new = max(logsig(f) + m, i)
  f_exp = exp(logsig(f) + m - m_new)
  i_exp = exp(i - m_new)
  C_new = f_exp * C + i_exp * (k ⊗ v)
  n_new = f_exp * n + i_exp * k
  h = (C^T @ q) / max(|n·q|, exp(-m)) + eps
```

### sLSTM (Scalar LSTM - TiRex)
```
States: (y, c, n, m)
  y: Hidden state [B, H]
  c: Cell state [B, H]
  n: Normalizer [B, H]
  m: Running max [B, H]

Gates: i, f, z, o (input, forget, cell, output) - all [B, H]
Recurrent kernel: R [K, R*H, H]

Recurrence (from TiRex cell.py:160-182):
  Ry = matmul(y_prev, R)  # Recurrent connection
  raw = Wx + Ry + b
  (iraw, fraw, zraw, oraw) = split(raw, 4)

  # Exponential gating (eq 15-17 from xlstm paper)
  logfplusm = m + logsigmoid(clamp(fraw, max=15))
  m_new = where(n==0, iraw, max(iraw, logfplusm))
  o_gate = sigmoid(oraw)
  i_gate = min(exp(iraw - m_new), 1.0)
  f_gate = min(exp(logfplusm - m_new), 1.0)
  z_gate = tanh(zraw)

  c_new = f_gate * c + i_gate * z_gate  # eq 8
  n_new = f_gate * n + i_gate            # eq 9
  h_new = o_gate * c_new / n_new         # eq 10
```

**Key Difference**: sLSTM uses scalar recurrence with a recurrent weight matrix R, while mLSTM uses matrix-based outer products like attention.

## TiRex MAD Block Hierarchy

### 1. sLSTMCellMLX
**Purpose**: Core sLSTM recurrence with Metal kernels

```python
@dataclass
class sLSTMCellConfig:
    embedding_dim: int
    num_heads: int
    num_states: int = 4
    num_gates: int = 4
    backend: Literal["mlx_pure", "mlx_metal"] = "mlx_metal"

    @property
    def head_dim(self) -> int:
        return self.embedding_dim // self.num_heads


class sLSTMCellMLX(nn.Module):
    """
    Scalar LSTM cell with exponential gating.

    Implements equations 8-17 from xlstm paper (https://arxiv.org/pdf/2405.04517)
    using MLX operations with optional Metal kernels for recurrence.

    Inputs:
        x: [S, B, G*H] - Gates input (4 gates concatenated)
        state: [4, B, H] - Previous states (y, c, n, m)

    Outputs:
        y: [S, B, H] - Hidden states
        state: [4, B, H] - Updated states

    Metal Kernel Opportunities:
    - slstm_recurrent_step: Single-step recurrence (like mlstm_recurrent_step)
    - slstm_sequential: Python loop over steps
    - slstm_chunkwise: Parallel chunked processing (if applicable)
    """

    def __init__(self, config: sLSTMCellConfig):
        self.config = config
        self.recurrent_kernel = mx.zeros(
            (config.num_heads, config.head_dim, config.num_gates * config.head_dim)
        )
        self.bias = mx.zeros((config.num_heads * config.num_gates * config.head_dim,))

    def __call__(
        self,
        x: mx.array,
        state: Optional[mx.array] = None
    ) -> Tuple[mx.array, mx.array]:
        """Forward pass using Metal kernel for recurrence"""
        if state is None:
            state = self._init_state(x)

        if self.config.backend == "mlx_metal":
            return self._forward_metal(x, state)
        else:
            return self._forward_pure(x, state)
```

### 2. LinearHeadwiseExpandMLX
**Purpose**: Per-head linear projection with efficient einsum

```python
class LinearHeadwiseExpandMLX(nn.Module):
    """
    Head-wise linear expansion using MLX einsum.

    From TiRex layer.py:33-49.

    Inputs:
        x: [B, S, D] where D = num_heads * head_dim

    Outputs:
        y: [B, S, out_features]

    Weight: [num_heads, out_features_per_head, in_features_per_head]
    Uses einsum: "...hd,hod->...ho"
    """

    def __init__(
        self,
        in_features: int,
        num_heads: int,
        expand_factor_up: float = 1.0
    ):
        assert num_heads <= in_features
        assert in_features % num_heads == 0

        self.num_heads = num_heads
        out_features = round(expand_factor_up * in_features)
        out_features_per_head = out_features // num_heads
        in_features_per_head = in_features // num_heads

        self.weight = mx.zeros((num_heads, out_features_per_head, in_features_per_head))

    def __call__(self, x: mx.array) -> mx.array:
        # x: [..., D] -> [..., num_heads, head_dim]
        shape = x.shape
        x = x.reshape(*shape[:-1], self.num_heads, -1)
        # Einsum: [..., num_heads, head_dim] @ [num_heads, out_per_head, in_per_head]
        # -> [..., num_heads, out_per_head]
        x = mx.einsum("...hd,hod->...ho", x, self.weight)
        x = x.reshape(*shape[:-1], -1)
        return x
```

### 3. sLSTMLayerMLX
**Purpose**: Complete sLSTM layer with gates, cell, and normalization

```python
@dataclass
class sLSTMLayerConfig:
    embedding_dim: int
    num_heads: int
    num_states: int = 4
    num_gates: int = 4
    backend: Literal["mlx_pure", "mlx_metal"] = "mlx_metal"


class sLSTMLayerMLX(nn.Module):
    """
    sLSTM layer matching TiRex structure.

    From TiRex layer.py:11-31.

    Structure:
        x -> fgate(x), igate(x), zgate(x), ogate(x) -> concat -> sLSTMCell -> norm -> y

    Components:
        - 4x LinearHeadwiseExpand for gates (f, i, z, o)
        - sLSTMCellMLX for recurrence
        - MultiHeadLayerNorm for output normalization
    """

    def __init__(self, config: sLSTMLayerConfig):
        self.config = config

        # Gate projections
        self.fgate = LinearHeadwiseExpandMLX(config.embedding_dim, config.num_heads)
        self.igate = LinearHeadwiseExpandMLX(config.embedding_dim, config.num_heads)
        self.zgate = LinearHeadwiseExpandMLX(config.embedding_dim, config.num_heads)
        self.ogate = LinearHeadwiseExpandMLX(config.embedding_dim, config.num_heads)

        # sLSTM cell
        self.slstm_cell = sLSTMCellMLX(
            sLSTMCellConfig(
                embedding_dim=config.embedding_dim,
                num_heads=config.num_heads,
                num_states=config.num_states,
                num_gates=config.num_gates,
                backend=config.backend
            )
        )

        # Multi-head layer norm (per-head normalization)
        self.group_norm = MultiHeadLayerNorm(
            num_heads=config.num_heads,
            head_dim=config.embedding_dim // config.num_heads,
            eps=1e-6,
            use_weight=True,
            use_bias=False,
            force_float32_reductions=True
        )

    def __call__(
        self,
        x: mx.array,
        state: Optional[mx.array] = None
    ) -> Tuple[mx.array, Optional[mx.array]]:
        # Project to gates
        x_g = mx.concatenate([
            self.fgate(x),
            self.igate(x),
            self.zgate(x),
            self.ogate(x)
        ], axis=-1)

        # sLSTM recurrence
        y, state = self.slstm_cell(x_g, state)

        # Normalize and reshape
        # y: [B, NH, S, DH] -> transpose -> [B, S, NH, DH] -> norm -> flatten
        y = self.group_norm(y).transpose(1, 2).reshape(x.shape)

        return y, state
```

### 4. sLSTMBlockMLX
**Purpose**: Complete sLSTM block with pre-norm, residual, and FFN

```python
@dataclass
class sLSTMBlockConfig:
    embedding_dim: int
    num_heads: int
    ffn_proj_factor: float = 2.6667
    num_states: int = 4
    num_gates: int = 4
    backend: Literal["mlx_pure", "mlx_metal"] = "mlx_metal"
    norm_eps: float = 1e-6
    use_bias: bool = False
    dropout: float = 0.0


class sLSTMBlockMLX(nn.Module):
    """
    Complete sLSTM block matching TiRex structure.

    From TiRex block.py:12-26.

    Structure:
        x -> norm_slstm -> sLSTMLayer -> (+) residual
        x -> norm_ffn -> FFN -> (+) residual

    Matches xLSTMBlock pattern but with sLSTM instead of mLSTM.
    """

    def __init__(self, config: sLSTMBlockConfig):
        self.config = config

        # Pre-normalization for sLSTM
        self.norm_slstm = RMSNorm(
            num_features=config.embedding_dim,
            eps=config.norm_eps,
            use_weight=True,
            use_bias=config.use_bias,
            force_float32_reductions=True
        )

        # sLSTM layer
        self.slstm_layer = sLSTMLayerMLX(
            sLSTMLayerConfig(
                embedding_dim=config.embedding_dim,
                num_heads=config.num_heads,
                num_states=config.num_states,
                num_gates=config.num_gates,
                backend=config.backend
            )
        )

        # Pre-normalization for FFN
        self.norm_ffn = RMSNorm(
            num_features=config.embedding_dim,
            eps=config.norm_eps,
            use_weight=True,
            use_bias=config.use_bias,
            force_float32_reductions=True
        )

        # Feed-forward network (reuse from mLSTM)
        up_proj_dim = round(config.embedding_dim * config.ffn_proj_factor / 64) * 64
        self.ffn = GatedFFN(
            FFNConfig(
                embedding_dim=config.embedding_dim,
                proj_factor=config.ffn_proj_factor,
                act_fn="swish",
                use_bias=config.use_bias,
                dropout=config.dropout
            )
        )

    def __call__(
        self,
        x: mx.array,
        state: Optional[mx.array] = None
    ) -> Tuple[mx.array, Optional[mx.array]]:
        # sLSTM branch: x + sLSTM(norm(x))
        x_norm = self.norm_slstm(x)
        x_slstm, new_state = self.slstm_layer(x_norm, state)
        x = x + x_slstm

        # FFN branch: x + FFN(norm(x))
        x_norm = self.norm_ffn(x)
        x_ffn = self.ffn(x_norm)
        x = x + x_ffn

        return x, new_state
```

### 5. PatchedTokenizerMLX
**Purpose**: Time-series patching and tokenization

```python
@dataclass
class PatchedTokenizerConfig:
    patch_size: int
    nan_mask_value: float = 0.0


class PatchedTokenizerMLX(nn.Module):
    """
    Patched tokenizer for time-series data.

    From TiRex patcher.py.

    Transforms raw time-series into patches:
        [B, T] -> [B, num_patches, patch_size * 2]

    The *2 is because we concatenate value and mask:
        [value, mask]

    This is NOT a neural block - it's a preprocessing step.
    But in MAD, we can make it a block for clean wiring.
    """

    def __init__(self, config: PatchedTokenizerConfig):
        self.patch_size = config.patch_size
        self.nan_mask_value = config.nan_mask_value

    def input_transform(
        self,
        context: mx.array
    ) -> Tuple[mx.array, dict]:
        """
        Transform time-series into patches.

        Args:
            context: [B, T] time-series

        Returns:
            patches: [B, num_patches, patch_size * 2]
            state: Dict with normalization stats
        """
        B, T = context.shape

        # Compute normalization stats (mean/std per series)
        mask = ~mx.isnan(context)
        mean = mx.sum(mx.where(mask, context, 0.0), axis=-1, keepdims=True) / mx.sum(mask, axis=-1, keepdims=True)
        std = mx.sqrt(
            mx.sum(mx.where(mask, (context - mean)**2, 0.0), axis=-1, keepdims=True)
            / mx.sum(mask, axis=-1, keepdims=True)
        )

        # Normalize
        context_norm = mx.where(mask, (context - mean) / (std + 1e-8), self.nan_mask_value)

        # Reshape into patches
        num_patches = T // self.patch_size
        context_patched = context_norm[:, :num_patches * self.patch_size].reshape(
            B, num_patches, self.patch_size
        )
        mask_patched = mask[:, :num_patches * self.patch_size].reshape(
            B, num_patches, self.patch_size
        ).astype(mx.float32)

        # Concatenate [value, mask]
        patches = mx.concatenate([context_patched, mask_patched], axis=-1)

        state = {"mean": mean, "std": std}

        return patches, state

    def output_transform(
        self,
        prediction: mx.array,
        state: dict
    ) -> mx.array:
        """
        Denormalize prediction patches back to time-series.

        Args:
            prediction: [B, num_quantiles, num_patches, patch_size]
            state: Dict with mean/std from input_transform

        Returns:
            denorm: [B, num_quantiles, T] where T = num_patches * patch_size
        """
        mean = state["mean"]
        std = state["std"]

        # Denormalize
        prediction = prediction * std[:, None, None] + mean[:, None, None]

        # Flatten patches
        B, Q, P, PS = prediction.shape
        prediction = prediction.reshape(B, Q, P * PS)

        return prediction
```

### 6. ResidualBlockMLX
**Purpose**: Input/output embedding with residual connection

```python
class ResidualBlockMLX(nn.Module):
    """
    Residual block for input/output embeddings.

    From TiRex tirex.py:176-188.

    Structure:
        x -> hidden_layer -> ReLU -> output_layer -> (+) residual_layer(x)
    """

    def __init__(self, in_dim: int, h_dim: int, out_dim: int):
        self.hidden_layer = nn.Linear(in_dim, h_dim, bias=False)
        self.output_layer = nn.Linear(h_dim, out_dim, bias=False)
        self.residual_layer = nn.Linear(in_dim, out_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        hid = mx.maximum(self.hidden_layer(x), 0.0)  # ReLU
        out = self.output_layer(hid)
        res = self.residual_layer(x)
        return out + res
```

## Metal Kernel Implementation Strategy

### Priority 1: sLSTM Recurrent Step (Critical Path)
```metal
// mlx/metal/slstm_recurrent.metal

kernel void slstm_recurrent_step(
    device const T* q [[buffer(0)]],      // [B, NH, DH]
    device const T* k [[buffer(1)]],      // [B, NH, DH]
    device const T* v [[buffer(2)]],      // [B, NH, DH]
    device const T* i_preact [[buffer(3)]], // [B, NH]
    device const T* f_preact [[buffer(4)]], // [B, NH]
    device const T* c_state [[buffer(5)]],  // [B, NH, DH]
    device const T* n_state [[buffer(6)]],  // [B, NH, DH]
    device const T* m_state [[buffer(7)]],  // [B, NH]
    device T* h_out [[buffer(8)]],       // [B, NH, DH]
    device T* c_new [[buffer(9)]],       // [B, NH, DH]
    device T* n_new [[buffer(10)]],      // [B, NH, DH]
    device T* m_new [[buffer(11)]],      // [B, NH]
    constant float& eps [[buffer(12)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // Implement equations 8-17 from xlstm paper
    // Similar to mlstm_recurrent_step but simpler (scalar, not matrix)
}
```

### Priority 2: sLSTM Sequential (Python Loop)
```python
def slstm_sequential(
    x_gates: mx.array,  # [B, S, 4*H]
    R: mx.array,        # [NH, DH, 4*DH]
    b: mx.array,        # [4*H]
    state: mx.array     # [4, B, H]
) -> Tuple[mx.array, mx.array]:
    """
    Sequential sLSTM using Python loop.
    Similar to mlstm_sequential but for sLSTM.
    """
    S = x_gates.shape[1]
    h_list = []

    for t in range(S):
        x_t = x_gates[:, t, :]
        h_t, state = slstm_recurrent_step_mlx(x_t, R, b, state)
        h_list.append(h_t)

    return mx.stack(h_list, axis=1), state
```

### Priority 3: Chunkwise (Optional Optimization)
- Only implement if sLSTM allows parallel chunking
- May not be applicable if recurrent kernel R creates dependencies
- Defer until basic implementation works

## MAD Wiring for TiRex

```python
from xlstm_metal.wiring.core import MADWiring, BlockSpec, BlockType, BackendType

def create_tirex_wiring(config: dict) -> MADWiring:
    """
    Create MAD wiring for TiRex model.

    Structure:
        input -> tokenizer -> input_embedding -> slstm_0 -> ... -> slstm_n ->
        out_norm -> output_embedding -> output
    """

    blocks = {}

    # 1. Tokenizer block
    blocks["tokenizer"] = BlockSpec(
        name="tokenizer",
        block_type=BlockType.TOKENIZER,
        backend=BackendType.MLX,
        params={
            "patch_size": config["input_patch_size"],
            "nan_mask_value": config.get("nan_mask_value", 0.0)
        }
    )

    # 2. Input embedding
    blocks["input_embedding"] = BlockSpec(
        name="input_embedding",
        block_type=BlockType.EMBEDDING,  # Reuse or create RESIDUAL_BLOCK type
        backend=BackendType.MLX,
        params={
            "in_dim": config["input_patch_size"] * 2,
            "h_dim": config["input_ff_dim"],
            "out_dim": config["block_kwargs"]["embedding_dim"]
        }
    )

    # 3. sLSTM blocks
    num_blocks = config["block_kwargs"]["num_blocks"]
    for i in range(num_blocks):
        blocks[f"slstm_{i}"] = BlockSpec(
            name=f"slstm_{i}",
            block_type=BlockType.SLSTM,
            backend=BackendType.MLX,
            params=config["block_kwargs"]
        )

    # 4. Output norm
    blocks["out_norm"] = BlockSpec(
        name="out_norm",
        block_type=BlockType.NORM,
        backend=BackendType.MLX,
        params={
            "embedding_dim": config["block_kwargs"]["embedding_dim"],
            "eps": 1e-6
        }
    )

    # 5. Output embedding
    blocks["output_embedding"] = BlockSpec(
        name="output_embedding",
        block_type=BlockType.EMBEDDING,
        backend=BackendType.MLX,
        params={
            "in_dim": config["block_kwargs"]["embedding_dim"],
            "h_dim": config["input_ff_dim"],
            "out_dim": len(config["quantiles"]) * config["output_patch_size"]
        }
    )

    # Create wiring
    wiring = MADWiring(blocks)

    # Add connections (sequential chain)
    wiring.add_connection("tokenizer", "input_embedding")
    wiring.add_connection("input_embedding", "slstm_0")

    for i in range(num_blocks - 1):
        wiring.add_connection(f"slstm_{i}", f"slstm_{i+1}")

    wiring.add_connection(f"slstm_{num_blocks-1}", "out_norm")
    wiring.add_connection("out_norm", "output_embedding")

    return wiring
```

## Implementation Order

1. ✅ Design complete (this document)
2. ⏳ Implement `LinearHeadwiseExpandMLX` (simple einsum)
3. ⏳ Implement `sLSTMCellMLX` pure Python version (no Metal yet)
4. ⏳ Implement `sLSTMLayerMLX`
5. ⏳ Implement `sLSTMBlockMLX`
6. ⏳ Implement `PatchedTokenizerMLX`
7. ⏳ Implement `ResidualBlockMLX`
8. ⏳ Extend `BlockType` enum to include `SLSTM`
9. ⏳ Update `WiredMADModel._instantiate_block` for sLSTM
10. ⏳ Create `create_tirex_wiring` function
11. ⏳ Test with small synthetic data
12. ⏳ Optimize with Metal kernels for `slstm_recurrent_step`

## Testing Strategy

1. **Unit Tests**: Test each component individually
   - LinearHeadwiseExpandMLX vs TiRex reference
   - sLSTMCellMLX vs TiRex reference (single step)
   - sLSTMLayerMLX vs TiRex reference (short sequence)

2. **Integration Tests**: Test MAD wiring
   - Build simple 1-block TiRex MAD model
   - Compare outputs with TiRex PyTorch

3. **Performance Tests**: Benchmark Metal kernels
   - Compare mlx_pure vs mlx_metal backends
   - Profile with MLX tools

## References

- TiRex sLSTM implementation: `src/tirex/models/slstm/`
- xLSTM paper: https://arxiv.org/pdf/2405.04517
- MLX Metal kernel guide: `mad/docs/components/kernels/MLX_Metal_Kernel_Guide.md`
- MAD wiring system: `mad/docs/components/mad/wiring/MAD_WIRING_SYSTEM.md`
