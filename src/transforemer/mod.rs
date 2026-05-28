pub mod attention;
pub mod decoder;
pub mod decoder_layer;
pub mod dropout;
pub mod encoder;
pub mod encoder_layer;
pub mod feedforward;
pub mod linear;
pub mod norm;
pub mod position;
pub mod relu;
pub mod softmax;
pub mod transformer;

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::fmt::Debug;

/// Trait representing numeric types that can be used in the transformer model.
/// This trait extends various arithmetic operations and provides additional
/// functionality for numeric conversions and mathematical operations.
pub trait Numeric:
    Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Copy
    + Clone
    + PartialOrd
    + PartialEq
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Default
    + Debug
    + Send
    + Sync
    + 'static
{
    /// Convert a usize value to Self
    fn from_usize(n: usize) -> Self;
    
    /// Convert an i32 value to Self
    fn from_i32(n: i32) -> Self;
    
    /// Convert an f32 value to Self
    fn from_f32(n: f32) -> Self;
    
    /// Convert an f64 value to Self
    fn from_f64(n: f64) -> Self;

    /// Compute the square root of self
    fn sqrt(self) -> Self;
    
    /// Compute the exponential of self
    fn exp(self) -> Self;
    
    /// Compute the natural logarithm of self
    fn ln(self) -> Self;
    
    /// Compute the absolute value of self
    fn abs(self) -> Self;

    /// Return the value of zero for this numeric type
    fn zero() -> Self {
        Self::default()
    }

    /// Return the value of one for this numeric type
    fn one() -> Self {
        Self::from_usize(1)
    }

    /// Return the value of epsilon (a small positive number) for this numeric type
    fn epsilon() -> Self;

    /// Check if the value is finite (not infinite and not NaN)
    fn is_finite(self) -> bool;

    /// Convert self to f32
    fn to_f32(self) -> f32;

    /// Convert self to f64
    fn to_f64(self) -> f64;
}

// Implement Numeric for common numeric types
impl Numeric for f32 {
    fn from_usize(n: usize) -> Self { n as f32 }
    fn from_i32(n: i32) -> Self { n as f32 }
    fn from_f32(n: f32) -> Self { n }
    fn from_f64(n: f64) -> Self { n as f32 }
    fn sqrt(self) -> Self { self.sqrt() }
    fn exp(self) -> Self { self.exp() }
    fn ln(self) -> Self { self.ln() }
    fn abs(self) -> Self { self.abs() }
    fn epsilon() -> Self { std::f32::EPSILON }
    fn is_finite(self) -> bool { self.is_finite() }
    fn to_f32(self) -> f32 { self }
    fn to_f64(self) -> f64 { self as f64 }
}

impl Numeric for f64 {
    fn from_usize(n: usize) -> Self { n as f64 }
    fn from_i32(n: i32) -> Self { n as f64 }
    fn from_f32(n: f32) -> Self { n as f64 }
    fn from_f64(n: f64) -> Self { n }
    fn sqrt(self) -> Self { self.sqrt() }
    fn exp(self) -> Self { self.exp() }
    fn ln(self) -> Self { self.ln() }
    fn abs(self) -> Self { self.abs() }
    fn epsilon() -> Self { std::f64::EPSILON }
    fn is_finite(self) -> bool { self.is_finite() }
    fn to_f32(self) -> f32 { self as f32 }
    fn to_f64(self) -> f64 { self }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_numeric_operations() {
        assert_eq!(f32::from_usize(9).sqrt(), 3.0);
        assert_eq!(f64::from_i32(-5).abs(), 5.0);
        assert!(f32::epsilon() > 0.0 && f32::epsilon() < 0.00001);
        assert!(f64::one().exp().ln().is_finite());
    }
}
