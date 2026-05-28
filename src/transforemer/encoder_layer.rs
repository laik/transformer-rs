use super::{
    attention::{MultiHeadAttention, MultiHeadAttentionParameter},
    feedforward::{FeedForward, FeedForwardParameter},
    norm::{LayerNorm, LayerNormParameter},
    Numeric,
};

pub struct EncoderLayerParameter<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
> {
    pub self_attention: MultiHeadAttentionParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>,
    pub feed_forward: FeedForwardParameter<T, DIM, DIM_HID>,
    pub layer_norm1: LayerNormParameter<T, DIM>,
    pub layer_norm2: LayerNormParameter<T, DIM>,
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
        const DIM_HID: usize,
    > EncoderLayerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>
{
    pub fn new() -> Self {
        Self {
            self_attention: MultiHeadAttentionParameter::new(),
            feed_forward: FeedForwardParameter::new(),
            layer_norm1: LayerNormParameter::new(),
            layer_norm2: LayerNormParameter::new(),
        }
    }
    
    pub fn count(&self) -> usize {
        self.self_attention.count() + self.feed_forward.count() + self.layer_norm1.count() + self.layer_norm2.count()
    }
}

pub struct EncoderLayer<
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
    > EncoderLayer<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>
{
    pub fn forward(
        input: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &EncoderLayerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>,
    ) {
        // Self-attention block
        let mut self_attn_out = [[T::zero(); DIM]; DEP];
        MultiHeadAttention::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>::forward(
            input, input, input, &mut self_attn_out, &lp.self_attention,
        );
        
        // Add & Norm 1
        let mut norm1_out = [[T::zero(); DIM]; DEP];
        for i in 0..DEP {
            let mut residual = [T::zero(); DIM];
            for j in 0..DIM {
                residual[j] = input[i][j] + self_attn_out[i][j];
            }
            LayerNorm::<T, DIM>::forward(&residual, &mut norm1_out[i], &lp.layer_norm1);
        }
        
        // Feed-forward block (process each position independently)
        for i in 0..DEP {
            let mut ff_out = [T::zero(); DIM];
            FeedForward::<T, DIM, DIM_HID>::forward(&norm1_out[i], &mut ff_out, &lp.feed_forward);
            
            // Add & Norm 2
            let mut residual = [T::zero(); DIM];
            for j in 0..DIM {
                residual[j] = norm1_out[i][j] + ff_out[j];
            }
            LayerNorm::<T, DIM>::forward(&residual, &mut output[i], &lp.layer_norm2);
        }
    }
}
