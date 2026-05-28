use super::{
    decoder::{Decoder, DecoderParameter},
    encoder::{Encoder, EncoderParameter},
    Numeric,
};

/// Transformer model parameters
pub struct TransformerParameter<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
    const ENC_LAYERS: usize,
    const DEC_LAYERS: usize,
> {
    pub encoder: EncoderParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS>,
    pub decoder: DecoderParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, DEC_LAYERS>,
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
        const DIM_HID: usize,
        const ENC_LAYERS: usize,
        const DEC_LAYERS: usize,
    > TransformerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS>
{
    pub fn new() -> Self {
        Self {
            encoder: EncoderParameter::new(),
            decoder: DecoderParameter::new(),
        }
    }
    
    pub fn count(&self) -> usize {
        self.encoder.count() + self.decoder.count()
    }
}

/// Main Transformer struct
pub struct Transformer<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
    const DIM_HID: usize,
    const ENC_LAYERS: usize,
    const DEC_LAYERS: usize,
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
        const ENC_LAYERS: usize,
        const DEC_LAYERS: usize,
    > Transformer<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS>
{
    /// Forward pass for the complete Transformer
    /// src: source sequence (input to encoder)
    /// tgt: target sequence (input to decoder)
    /// output: output tensor
    pub fn forward(
        src: &[[T; DIM]; DEP],
        tgt: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &TransformerParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS>,
    ) {
        // Encoder pass
        let mut memory = [[T::zero(); DIM]; DEP];
        Encoder::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS>::forward(
            src,
            &mut memory,
            &lp.encoder,
        );
        
        // Decoder pass (uses encoder output as memory)
        Decoder::<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, DEC_LAYERS>::forward(
            tgt,
            &memory,
            output,
            &lp.decoder,
        );
    }
}
