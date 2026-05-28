use super::Numeric;

pub struct Softmax<T: Numeric, const DIM: usize, const DEP: usize> {
    __marker: std::marker::PhantomData<T>,
}

/// The `Softmax` struct represents a softmax layer in the transformer model.
/// It takes an input tensor and applies softmax activation function to it.
/// The softmax function is defined as:
///
impl<T: Numeric, const DIM: usize, const DEP: usize> Softmax<T, DIM, DEP> {
    pub fn forward(input: &[[T; DIM]; DEP], output: &mut [[T; DIM]; DEP]) {
        for i in 0..DIM {
            // Find max for numerical stability
            let mut max_val = input[0][i];
            for j in 1..DEP {
                if input[j][i] > max_val {
                    max_val = input[j][i];
                }
            }
            
            // Compute exp(x - max) and sum
            let mut sum = T::zero();
            for j in 0..DEP {
                output[j][i] = (input[j][i] - max_val).exp();
                sum += output[j][i];
            }
            
            // Normalize
            for j in 0..DEP {
                output[j][i] = output[j][i] / sum;
            }
        }
    }
}
