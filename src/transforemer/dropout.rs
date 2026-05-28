use super::Numeric;
use rand::{thread_rng, Rng};

/// The `Dropout` struct represents a dropout layer in the transformer model.
/// It takes an input tensor and applies dropout to it. Dropout is a regularization technique
/// that randomly sets a fraction of input units to 0 at each update during training.
///
/// # Type Parameters
///
/// - `T`: The numeric type used in the transformer model.
/// - `DIM`: The dimension of the input tensor.
pub struct Dropout<T: Numeric, const DIM: usize> {
    __marker: std::marker::PhantomData<T>,
}

impl<T: Numeric, const DIM: usize> Dropout<T, DIM> {
    /// Apply dropout to the input.
    /// This function sets a fraction `p` of elements in the input to zero randomly during training.
    ///
    /// # Arguments
    ///
    /// * `input` - A mutable reference to the input tensor.
    /// * `output` - A mutable reference to the output tensor.
    /// * `p` - The dropout probability, where `0 <= p <= 1`.
    pub fn forward(input: &[T; DIM], output: &mut [T; DIM], p: T) {
        let mut rng = thread_rng();
        for i in 0..DIM {
            if rng.gen::<f64>() < p.to_f64() {
                output[i] = T::zero(); // Drop this value
            } else {
                output[i] = input[i];
            }
        }
    }
}
