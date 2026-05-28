# transformer-rs

-------------------------------------
A simple Transformer implementation in Rust (**Work in Progress**)

## Architecture Overview

This project implements a Transformer model from scratch in Rust, following the original "Attention Is All You Need" paper architecture.

```
┌─────────────────────────────────────────────────────────────┐
│                        Transformer                           │
├─────────────────────────────────────────────────────────────┤
│  ┌─────────────┐         ┌─────────────┐                    │
│  │   Encoder   │         │   Decoder   │                    │
│  │  (6 layers) │         │  (6 layers) │                    │
│  └──────┬──────┘         └──────┬──────┘                    │
│         │                       │                           │
│  ┌──────▼──────┐         ┌──────▼──────┐                    │
│  │ EncoderLayer│         │ DecoderLayer│                    │
│  │ ┌─────────┐ │         │ ┌─────────┐ │                    │
│  │ │MultiHead│ │         │ │Masked   │ │                    │
│  │ │Attention│ │         │ │MultiHead│ │                    │
│  │ └────┬────┘ │         │ │Attention│ │                    │
│  │      │      │         │ └────┬────┘ │                    │
│  │ ┌────▼────┐ │         │      │      │                    │
│  │ │Add&Norm │ │         │ ┌────▼────┐ │                    │
│  │ └────┬────┘ │         │ │Add&Norm │ │                    │
│  │      │      │         │ └────┬────┘ │                    │
│  │ ┌────▼────┐ │         │ ┌────▼────┐ │                    │
│  │ │Feed     │ │         │ │MultiHead│ │                    │
│  │ │Forward  │ │         │ │Attention│ │                    │
│  │ └────┬────┘ │         │ └────┬────┘ │                    │
│  │      │      │         │      │      │                    │
│  │ ┌────▼────┐ │         │ ┌────▼────┐ │                    │
│  │ │Add&Norm │ │         │ │Add&Norm │ │                    │
│  │ └─────────┘ │         │ └────┬────┘ │                    │
│  └─────────────┘         │      │      │                    │
│                          │ ┌────▼────┐ │                    │
│                          │ │Feed     │ │                    │
│                          │ │Forward  │ │                    │
│                          │ └────┬────┘ │                    │
│                          │      │      │                    │
│                          │ ┌────▼────┐ │                    │
│                          │ │Add&Norm │ │                    │
│                          │ └─────────┘ │                    │
│                          └─────────────┘                    │
└─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
src/
├── main.rs                 # Entry point
└── transforemer/
    ├── mod.rs              # Core Numeric trait and type definitions
    ├── transformer.rs      # Main Transformer struct
    ├── attention.rs        # Multi-Head Attention mechanism
    ├── encoder.rs          # Encoder stack
    ├── decoder.rs          # Decoder stack
    ├── encoder_layer.rs    # Single encoder layer
    ├── decoder_layer.rs    # Single decoder layer
    ├── feedforward.rs      # Position-wise Feed-Forward Network
    ├── linear.rs           # Linear transformation layers
    ├── norm.rs             # Layer Normalization
    ├── dropout.rs          # Dropout regularization
    ├── softmax.rs          # Softmax activation
    ├── position.rs         # Positional Encoding
    └── relu.rs             # ReLU activation (placeholder)
```

## Model Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| DIM | `512` | Embedding dimension |
| DEP | `20` | Sequence length |
| DIM_HID | `2048` | Feed-Forward hidden layer dimension |
| HEAD_SIZE | `8` | Number of attention heads |
| ENC_LAYER_CNT | `6` | Number of encoder layers |
| DEC_LAYER_CNT | `6` | Number of decoder layers |

## Core Components

### 1. Numeric Trait (`mod.rs`)
Defines the numeric type interface for generic computation:
- Supports `f32` and `f64`
- Provides arithmetic operations, conversions, and mathematical functions

### 2. Multi-Head Attention (`attention.rs`)
Implements the scaled dot-product attention:
```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```
- Parallel attention heads for different representation subspaces
- Dropout for regularization
- Output concatenation and linear projection

### 3. Encoder Layer (`encoder_layer.rs`)
Each encoder layer consists of:
- Multi-Head Self-Attention
- Add & Layer Normalization
- Feed-Forward Network
- Add & Layer Normalization

### 4. Decoder Layer (`decoder_layer.rs`)
Each decoder layer consists of:
- Masked Multi-Head Self-Attention
- Add & Layer Normalization
- Multi-Head Cross-Attention (encoder-decoder)
- Add & Layer Normalization
- Feed-Forward Network
- Add & Layer Normalization

### 5. Feed-Forward Network (`feedforward.rs`)
Position-wise fully connected network:
```
FFN(x) = max(0, xW1 + b1)W2 + b2
```

### 6. Layer Normalization (`norm.rs`)
Normalizes across the feature dimension:
```
LayerNorm(x) = (x - mean) / sqrt(var + ε) * γ + β
```

### 7. Linear Layer (`linear.rs`)
Matrix multiplication with bias:
```
y = xW + b
```
Supports both single and batch (multi) linear transformations.

### 8. Dropout (`dropout.rs`)
Randomly zeroes elements during training with probability `p`.

### 9. Softmax (`softmax.rs`)
Converts logits to probabilities:
```
softmax(x_i) = exp(x_i) / sum(exp(x_j))
```

## Performance Statistics

| Metric | Value |
|--------|-------|
| Parameters | `176,454,656` (~176M) |
| CPU Time | `127.080 s` |
| Real Time | `127.243 s` |
| Memory | `711,688,192 bytes` (~679 MB) |

## Usage

```rust
use transformer_rs::transforemer::*;

// Define model dimensions
const DIM: usize = 512;
const DEP: usize = 20;
const HEAD_SIZE: usize = 8;
const DIM_HEAD_SIZE: usize = DIM * HEAD_SIZE;

// Create transformer
let transformer = Transformer::<f32>::new();

// Prepare input (batch_size=1, seq_len=DEP, dim=DIM)
let input: [[f32; DIM]; DEP] = [[0.0; DIM]; DEP];
let mut output: [[f32; DIM]; DEP] = [[0.0; DIM]; DEP];

// Forward pass
transformer.forward(&input, &mut output);
```

## Building

```bash
cargo build --release
```

## Testing

```bash
cargo test
```

## Implementation Notes

- Uses const generics for compile-time dimension checking
- Generic over floating-point types (`f32`/`f64`)
- Stack-allocated arrays for fixed-size tensors
- No external deep learning frameworks (pure Rust implementation)

## References

- Vaswani et al., "Attention Is All You Need", NIPS 2017
