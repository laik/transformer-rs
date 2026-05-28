use super::{linear::{Linear, LinearParameter}, Numeric};

pub struct FeedForwardParameter<
    T: Numeric,
    const DIM: usize,
    const DIM_HID: usize,
> {
    pub linear1: LinearParameter<T, DIM, DIM_HID>,
    pub linear2: LinearParameter<T, DIM_HID, DIM>,
}

impl<T: Numeric, const DIM: usize, const DIM_HID: usize> FeedForwardParameter<T, DIM, DIM_HID> {
    pub fn new() -> Self {
        Self {
            linear1: LinearParameter::new(),
            linear2: LinearParameter::new(),
        }
    }
    
    pub fn count(&self) -> usize {
        self.linear1.count() + self.linear2.count()
    }
}

pub struct FeedForward<
    T: Numeric,
    const DIM: usize,
    const DIM_HID: usize,
> {
    __marker: std::marker::PhantomData<T>,
}

impl<T: Numeric, const DIM: usize, const DIM_HID: usize> FeedForward<T, DIM, DIM_HID> {
    /// Process a single sequence position
    pub fn forward(
        input: &[T; DIM],
        output: &mut [T; DIM],
        lp: &FeedForwardParameter<T, DIM, DIM_HID>,
    ) {
        // First linear layer: DIM -> DIM_HID
        let mut hidden: [T; DIM_HID] = [T::zero(); DIM_HID];
        Linear::<T, DIM, DIM_HID>::forward(input, &mut hidden, &lp.linear1);
        
        // ReLU activation
        for i in 0..DIM_HID {
            if hidden[i] < T::zero() {
                hidden[i] = T::zero();
            }
        }
        
        // Second linear layer: DIM_HID -> DIM
        Linear::<T, DIM_HID, DIM>::forward(&hidden, output, &lp.linear2);
    }
    
    /// Process a batch of sequence positions
    pub fn forward_batch<const DEP: usize>(
        input: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &FeedForwardParameter<T, DIM, DIM_HID>,
    ) {
        for i in 0..DEP {
            Self::forward(&input[i], &mut output[i], lp);
        }
    }
}
