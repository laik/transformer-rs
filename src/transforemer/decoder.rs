use super::{
    decoder_layer::{DecoderLayer, DecoderLayerParameter},
    Numeric,
};

pub struct DecoderParameter<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
    const NUM_LAYERS: usize,
> {
    pub layers: [DecoderLayerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>; NUM_LAYERS],
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
        const DIM_HID: usize,
        const NUM_LAYERS: usize,
    > DecoderParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, NUM_LAYERS>
{
    pub fn new() -> Self {
        Self {
            layers: std::array::from_fn(|_| DecoderLayerParameter::new()),
        }
    }
    
    pub fn count(&self) -> usize {
        self.layers.iter().map(|l| l.self_attention.count() + l.cross_attention.count() + l.feed_forward.count()).sum()
    }
}

pub struct Decoder<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
    const NUM_LAYERS: usize,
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
        const NUM_LAYERS: usize,
    > Decoder<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, NUM_LAYERS>
{
    /// Forward pass for decoder
    /// tgt: target sequence input (from decoder)
    /// memory: encoder output
    /// output: output tensor
    pub fn forward(
        tgt: &[[T; DIM]; DEP],
        memory: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &DecoderParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, NUM_LAYERS>,
    ) {
        let mut temp_in = *tgt;
        let mut temp_out = [[T::zero(); DIM]; DEP];
        
        for layer_idx in 0..NUM_LAYERS {
            DecoderLayer::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>::forward(
                &temp_in,
                memory,
                &mut temp_out,
                &lp.layers[layer_idx],
            );
            // Swap for next layer
            temp_in = temp_out;
        }
        
        *output = temp_out;
    }
}
