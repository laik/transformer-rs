use super::Numeric;
use std::default::Default;

pub struct Position<T: Numeric> {
    __marker: std::marker::PhantomData<T>,
}

impl<T: Numeric> Default for Position<T> {
    fn default() -> Self {
        Position {
            __marker: std::marker::PhantomData,
        }
    }
}

impl<T: Numeric> Position<T> {
    // 其他实现...
}
