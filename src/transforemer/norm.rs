use super::Numeric;

pub struct LayerNormParameter<T: Numeric, const DIM: usize> {
    pub weights: Vec<T>,
    pub bias: Vec<T>,
}

impl<T: Numeric, const DIM: usize> LayerNormParameter<T, DIM> {
    pub fn new() -> Self {
        Self {
            weights: vec![T::one(); DIM],
            bias: vec![T::zero(); DIM],
        }
    }
    
    pub fn count(&self) -> usize {
        DIM * 2
    }
}

pub struct LayerNorm<T: Numeric, const DIM: usize> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: Numeric, const DIM: usize> LayerNorm<T, DIM> {
    pub fn forward(input: &[T; DIM], output: &mut [T; DIM], lp: &LayerNormParameter<T, DIM>) {
        let mut sum: T = T::zero();
        let mut sum2: T = T::zero();

        for i in 0..DIM {
            sum += input[i];
            sum2 += input[i] * input[i];
        }

        let avg1 = sum / T::from_usize(DIM);
        let avg2 = sum2 / T::from_usize(DIM);
        let var = avg2 - avg1 * avg1;
        let sq_var = (var + T::from_f64(1e-5)).sqrt();

        for i in 0..DIM {
            output[i] = (input[i] - avg1) / sq_var * lp.weights[i] + lp.bias[i];
        }
    }
}
