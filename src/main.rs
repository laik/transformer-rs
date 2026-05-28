mod transforemer;

use transforemer::transformer::{Transformer, TransformerParameter};

fn main() {
    // Model hyperparameters
    const DIM: usize = 512;
    const DEP: usize = 20;
    const HEAD_SIZE: usize = 8;
    const DIM_HEAD_SIZE: usize = DIM / HEAD_SIZE; // 64
    const DIM_HID: usize = 2048;
    const ENC_LAYERS: usize = 6;
    const DEC_LAYERS: usize = 6;
    
    println!("Initializing Transformer model...");
    println!("  DIM: {}", DIM);
    println!("  DEP (sequence length): {}", DEP);
    println!("  HEAD_SIZE: {}", HEAD_SIZE);
    println!("  DIM_HEAD_SIZE: {}", DIM_HEAD_SIZE);
    println!("  DIM_HID: {}", DIM_HID);
    println!("  ENC_LAYERS: {}", ENC_LAYERS);
    println!("  DEC_LAYERS: {}", DEC_LAYERS);
    
    // Create model parameters
    let params: TransformerParameter<f32, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS> = 
        TransformerParameter::new();
    
    let param_count = params.count();
    println!("\nModel parameters: {}", param_count);
    
    // Create input tensors
    let src: [[f32; DIM]; DEP] = [[0.0; DIM]; DEP];
    let tgt: [[f32; DIM]; DEP] = [[0.0; DIM]; DEP];
    let mut output = [[0.0; DIM]; DEP];
    
    println!("\nRunning forward pass...");
    let start = std::time::Instant::now();
    
    Transformer::<f32, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS>::forward(
        &src,
        &tgt,
        &mut output,
        &params,
    );
    
    let duration = start.elapsed();
    println!("Forward pass completed in {:?}", duration);
    println!("Output shape: [{}, {}]", output.len(), output[0].len());
    
    // Print first few output values
    println!("\nFirst 5 output values at position [0]:");
    for i in 0..5.min(DIM) {
        println!("  output[0][{}] = {}", i, output[0][i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_transformer_forward() {
        const DIM: usize = 64;
        const DEP: usize = 10;
        const HEAD_SIZE: usize = 4;
        const DIM_HEAD_SIZE: usize = DIM / HEAD_SIZE;
        const DIM_HID: usize = 256;
        const ENC_LAYERS: usize = 2;
        const DEC_LAYERS: usize = 2;
        
        let params: TransformerParameter<f32, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS> = 
            TransformerParameter::new();
        
        let src: [[f32; DIM]; DEP] = [[1.0; DIM]; DEP];
        let tgt: [[f32; DIM]; DEP] = [[0.5; DIM]; DEP];
        let mut output = [[0.0; DIM]; DEP];
        
        Transformer::<f32, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS>::forward(
            &src,
            &tgt,
            &mut output,
            &params,
        );
        
        // Check output is not all zeros (model is doing something)
        let sum: f32 = output.iter().map(|row| row.iter().sum::<f32>()).sum();
        assert!(sum != 0.0, "Output should not be all zeros");
    }
    
    #[test]
    fn test_parameter_count() {
        const DIM: usize = 512;
        const DEP: usize = 20;
        const HEAD_SIZE: usize = 8;
        const DIM_HEAD_SIZE: usize = DIM / HEAD_SIZE;
        const DIM_HID: usize = 2048;
        const ENC_LAYERS: usize = 6;
        const DEC_LAYERS: usize = 6;
        
        let params: TransformerParameter<f32, DIM, DEP, HEAD_SIZE, DIM_HEAD_SIZE, DIM_HID, ENC_LAYERS, DEC_LAYERS> = 
            TransformerParameter::new();
        
        let count = params.count();
        // Expected around 176M parameters based on readme
        assert!(count > 100_000_000, "Should have over 100M parameters, got {}", count);
        println!("Parameter count: {}", count);
    }
}
