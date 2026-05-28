use super::Numeric;

pub struct LinearParameter<T: Numeric, const IN_DIM: usize, const OUT_DIM: usize> {
    pub weights: Vec<Vec<T>>, // IN_DIM * OUT_DIM
    pub bias: Vec<T>,         // OUT_DIM
}

impl<T: Numeric, const IN_DIM: usize, const OUT_DIM: usize> LinearParameter<T, IN_DIM, OUT_DIM> {
    pub fn new() -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        
        // Xavier/Glorot initialization
        let scale = (6.0 / (IN_DIM + OUT_DIM) as f64).sqrt();
        
        let weights: Vec<Vec<T>> = (0..IN_DIM)
            .map(|_| {
                (0..OUT_DIM)
                    .map(|_| T::from_f64(rng.gen::<f64>() * 2.0 * scale - scale))
                    .collect()
            })
            .collect();
        
        let bias: Vec<T> = (0..OUT_DIM).map(|_| T::zero()).collect();
        
        Self { weights, bias }
    }
    
    pub fn count(&self) -> usize {
        IN_DIM * OUT_DIM + OUT_DIM
    }
}

pub struct Linear<T: Numeric, const IN_DIM: usize, const OUT_DIM: usize> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: Numeric, const IN_DIM: usize, const OUT_DIM: usize> Linear<T, IN_DIM, OUT_DIM> {
    pub fn forward(
        input: &[T; IN_DIM],
        output: &mut [T; OUT_DIM],
        lp: &LinearParameter<T, IN_DIM, OUT_DIM>,
    ) {
        for i in 0..OUT_DIM {
            output[i] = lp.bias[i];
            for j in 0..IN_DIM {
                output[i] += input[j] * lp.weights[j][i];
            }
        }
    }
}

pub struct MultiLinear<T: Numeric, const IN_DIM: usize, const OUT_DIM: usize, const DEP: usize> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: Numeric, const IN_DIM: usize, const OUT_DIM: usize, const DEP: usize>
    MultiLinear<T, IN_DIM, OUT_DIM, DEP>
{
    pub fn forward(
        input: &[[T; IN_DIM]; DEP],
        output: &mut [[T; OUT_DIM]; DEP],
        lp: &LinearParameter<T, IN_DIM, OUT_DIM>,
    ) {
        for k in 0..DEP {
            for i in 0..OUT_DIM {
                output[k][i] = lp.bias[i];
                for j in 0..IN_DIM {
                    output[k][i] += input[k][j] * lp.weights[j][i];
                }
            }
        }
    }
}
