use super::{
    dropout::Dropout,
    linear::{LinearParameter, Linear},
    softmax::Softmax,
    Numeric,
};

pub struct MultiHeadAttentionParameter<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
> {
    pub linear_q_p: [LinearParameter<T, DIM, DIM_HEAD_SIZE>; HEAD_SIZE],
    pub linear_k_p: [LinearParameter<T, DIM, DIM_HEAD_SIZE>; HEAD_SIZE],
    pub linear_v_p: [LinearParameter<T, DIM, DIM_HEAD_SIZE>; HEAD_SIZE],
    pub linear_p: LinearParameter<T, DIM, DIM>,
    pub dr: T,
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
    > MultiHeadAttentionParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>
{
    pub fn new() -> Self {
        Self {
            linear_q_p: std::array::from_fn(|_| LinearParameter::new()),
            linear_k_p: std::array::from_fn(|_| LinearParameter::new()),
            linear_v_p: std::array::from_fn(|_| LinearParameter::new()),
            linear_p: LinearParameter::new(),
            dr: T::from_f64(0.1),
        }
    }
    
    pub fn count(&self) -> usize {
        // Q, K, V projections: 3 * HEAD_SIZE * (DIM * DIM_HEAD_SIZE + DIM_HEAD_SIZE)
        // Output projection: DIM * DIM + DIM
        self.linear_q_p[0].count() * HEAD_SIZE * 3 + self.linear_p.count()
    }
}

pub struct MultiHeadAttention<
    T: Numeric,
    const DIM: usize,
    const DEP: usize,
    const HEAD_SIZE: usize,
    const DIM_HEAD_SIZE: usize,
> {
    __marker: std::marker::PhantomData<T>,
}

impl<
        T: Numeric,
        const DIM: usize,
        const DEP: usize,
        const HEAD_SIZE: usize,
        const DIM_HEAD_SIZE: usize,
    > MultiHeadAttention<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>
{
    pub fn forward(
        q_in: &[[T; DIM]; DEP],
        k_in: &[[T; DIM]; DEP],
        v_in: &[[T; DIM]; DEP],
        output: &mut [[T; DIM]; DEP],
        lp: &MultiHeadAttentionParameter<T, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE>,
    ) {
        // Scale factor: 1/sqrt(d_k) where d_k = DIM_HEAD_SIZE
        let scale = T::from_f64(1.0 / (DIM_HEAD_SIZE as f64).sqrt());
        
        // For each head, compute Q, K, V projections and attention
        // Output accumulator
        let mut head_outputs: [[[T; DIM_HEAD_SIZE]; DEP]; HEAD_SIZE] = [[[T::zero(); DIM_HEAD_SIZE]; DEP]; HEAD_SIZE];
        
        for h in 0..HEAD_SIZE {
            // Compute Q, K, V for this head
            let mut q_proj: [[T; DIM_HEAD_SIZE]; DEP] = [[T::zero(); DIM_HEAD_SIZE]; DEP];
            let mut k_proj: [[T; DIM_HEAD_SIZE]; DEP] = [[T::zero(); DIM_HEAD_SIZE]; DEP];
            let mut v_proj: [[T; DIM_HEAD_SIZE]; DEP] = [[T::zero(); DIM_HEAD_SIZE]; DEP];
            
            for seq in 0..DEP {
                Linear::<T, DIM, DIM_HEAD_SIZE>::forward(&q_in[seq], &mut q_proj[seq], &lp.linear_q_p[h]);
                Linear::<T, DIM, DIM_HEAD_SIZE>::forward(&k_in[seq], &mut k_proj[seq], &lp.linear_k_p[h]);
                Linear::<T, DIM, DIM_HEAD_SIZE>::forward(&v_in[seq], &mut v_proj[seq], &lp.linear_v_p[h]);
                
                // Apply dropout and scale to Q
                let mut q_dropped: [T; DIM_HEAD_SIZE] = [T::zero(); DIM_HEAD_SIZE];
                Dropout::<T, DIM_HEAD_SIZE>::forward(&q_proj[seq], &mut q_dropped, lp.dr);
                for i in 0..DIM_HEAD_SIZE {
                    q_proj[seq][i] = q_dropped[i] * scale;
                }
            }
            
            // Compute attention scores: Q @ K^T
            // scores[seq_i][seq_j] = sum_k(q[seq_i][k] * k[seq_j][k])
            let mut scores: [[T; DEP]; DEP] = [[T::zero(); DEP]; DEP];
            for i in 0..DEP {
                for j in 0..DEP {
                    for k in 0..DIM_HEAD_SIZE {
                        scores[i][j] += q_proj[i][k] * k_proj[j][k];
                    }
                }
            }
            
            // Apply softmax to scores
            let mut attn_weights: [[T; DEP]; DEP] = [[T::zero(); DEP]; DEP];
            Softmax::<T, DEP, DEP>::forward(&scores, &mut attn_weights);
            
            // Apply attention weights to V: attn_weights @ V
            // output[seq_i][d] = sum_j(attn_weights[seq_i][j] * v[j][d])
            for i in 0..DEP {
                for d in 0..DIM_HEAD_SIZE {
                    for j in 0..DEP {
                        head_outputs[h][i][d] += attn_weights[i][j] * v_proj[j][d];
                    }
                }
            }
        }
        
        // Concatenate heads and apply output projection
        // For simplicity, we interleave head outputs and project
        let mut concat_output: [[T; DIM]; DEP] = [[T::zero(); DIM]; DEP];
        for i in 0..DEP {
            for h in 0..HEAD_SIZE {
                for d in 0..DIM_HEAD_SIZE {
                    concat_output[i][h * DIM_HEAD_SIZE + d] = head_outputs[h][i][d];
                }
            }
        }
        
        // Final linear projection
        for i in 0..DEP {
            Linear::<T, DIM, DIM>::forward(&concat_output[i], &mut output[i], &lp.linear_p);
        }
    }
}
