use super::{
    encoder_layer::{EncoderLayer, EncoderLayerParameter},
    Numeric,
};

pub struct EncoderParameter<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
    const NUM_LAYERS: usize,
> {
    pub layers: [EncoderLayerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>; NUM_LAYERS],
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
        const DIM_HID: usize,
        const NUM_LAYERS: usize,
    > EncoderParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, NUM_LAYERS>
{
    pub fn new() -> Self {
        Self {
            layers: std::array::from_fn(|_| EncoderLayerParameter::new()),
        }
    }
    
    pub fn count(&self) -> usize {
        self.layers.iter().map(|l| l.count()).sum()
    }
}

pub struct Encoder<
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
    > Encoder<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, NUM_LAYERS>
{
    pub fn forward(
        input: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &EncoderParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, NUM_LAYERS>,
    ) {
        // Copy input to output for first layer
        let mut temp_in = *input;
        let mut temp_out = [[T::zero(); DIM]; DEP];
        
        for layer_idx in 0..NUM_LAYERS {
            EncoderLayer::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID>::forward(
                &temp_in,
                &mut temp_out,
                &lp.layers[layer_idx],
            );
            // Swap for next layer
            temp_in = temp_out;
        }
        
        *output = temp_out;
    }
}
