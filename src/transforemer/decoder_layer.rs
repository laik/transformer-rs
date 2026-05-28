use super::{
    attention::{MultiHeadAttention, MultiHeadAttentionParameter},
    feedforward::{FeedForward, FeedForwardParameter},
    norm::{LayerNorm, LayerNormParameter},
    Numeric,
};

pub struct DecoderLayerParameter<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
> {
    pub self_attention: MultiHeadAttentionParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>,
    pub cross_attention: MultiHeadAttentionParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>,
    pub feed_forward: FeedForwardParameter<T, DIM, DIM_HID>,
    pub layer_norm1: LayerNormParameter<T, DIM>,
    pub layer_norm2: LayerNormParameter<T, DIM>,
    pub layer_norm3: LayerNormParameter<T, DIM>,
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
        const DIM_HID: usize,
    > DecoderLayerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>
{
    pub fn new() -> Self {
        Self {
            self_attention: MultiHeadAttentionParameter::new(),
            cross_attention: MultiHeadAttentionParameter::new(),
            feed_forward: FeedForwardParameter::new(),
            layer_norm1: LayerNormParameter::new(),
            layer_norm2: LayerNormParameter::new(),
            layer_norm3: LayerNormParameter::new(),
        }
    }
}

pub struct DecoderLayer<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
> {
    __marker: std::marker::PhantomData<T>,
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
        const DIM_HID: usize,
    > DecoderLayer<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>
{
    /// Forward pass for decoder layer
    /// tgt: target sequence input (from decoder)
    /// memory: encoder output
    /// output: output tensor
    pub fn forward(
        tgt: &[[T; DIM]; DEP],
        memory: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &DecoderLayerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>,
    ) {
        // Self-attention block
        let mut self_attn_out = [[T::zero(); DIM]; DEP];
        MultiHeadAttention::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>::forward(
            tgt, tgt, tgt, &mut self_attn_out, &lp.self_attention,
        );
        
        // Add & Norm 1
        let mut norm1_out = [[T::zero(); DIM]; DEP];
        for i in 0..DEP {
            let mut residual = [T::zero(); DIM];
            for j in 0..DIM {
                residual[j] = tgt[i][j] + self_attn_out[i][j];
            }
            LayerNorm::<T, DIM>::forward(&residual, &mut norm1_out[i], &lp.layer_norm1);
        }
        
        // Cross-attention block (attends to encoder output)
        let mut cross_attn_out = [[T::zero(); DIM]; DEP];
        MultiHeadAttention::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>::forward(
            &norm1_out, memory, memory, &mut cross_attn_out, &lp.cross_attention,
        );
        
        // Add & Norm 2
        let mut norm2_out = [[T::zero(); DIM]; DEP];
        for i in 0..DEP {
            let mut residual = [T::zero(); DIM];
            for j in 0..DIM {
                residual[j] = norm1_out[i][j] + cross_attn_out[i][j];
            }
            LayerNorm::<T, DIM>::forward(&residual, &mut norm2_out[i], &lp.layer_norm2);
        }
        
        // Feed-forward block (process each position independently)
        for i in 0..DEP {
            let mut ff_out = [T::zero(); DIM];
            // Process one position at a time
            FeedForward::<T, DIM, DIM_HID>::forward(&norm2_out[i], &mut ff_out, &lp.feed_forward);
            
            // Add & Norm 3
            let mut residual = [T::zero(); DIM];
            for j in 0..DIM {
                residual[j] = norm2_out[i][j] + ff_out[j];
            }
            LayerNorm::<T, DIM>::forward(&residual, &mut output[i], &lp.layer_norm3);
        }
    }
}
