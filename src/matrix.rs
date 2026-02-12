use std::fmt;
use std::ops::{Add, Mul, Sub};

/// Generic Matrix struct that stores data in a flat (row-major) Vec.
#[derive(Debug, Clone)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T> Matrix<T>
where
    T: Copy + Default,
{
    /// Creates a new matrix with given dimensions, filled with T::default().
    pub fn new(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![T::default(); rows * cols],
        }
    }
    
    /// Creates a matrix of zeros (assuming T::default() is zero).
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self::new(rows, cols)
    }

    pub fn from(vec: Vec<T>, rows: usize, cols: usize) -> Self {
        assert_eq!(rows * cols, vec.len());
        Matrix {
            rows,
            cols,
            data: vec
        }
    }
    
    /// Returns the element at (row, col).
    #[inline(always)]
    pub fn get(&self, row: usize, col: usize) -> T {
        self.data[row * self.cols + col]
    }

    pub fn get_dim(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    
    /// Sets the element at (row, col) to the given value.
    #[inline(always)]
    pub fn set(&mut self, row: usize, col: usize, val: T) {
        self.data[row * self.cols + col] = val;
    }
}

/// Implement Display so that matrices can be printed.
impl<T> fmt::Display for Matrix<T>
where
    T: fmt::Display + Copy + Default,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..self.rows {
            let row: Vec<String> = (0..self.cols)
                .map(|j| format!("{}", self.get(i, j)))
                .collect();
            writeln!(f, "{}", row.join("\t"))?;
        }
        Ok(())
    }
}

/// Helper methods for matrix arithmetic.
impl<T> Matrix<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T>,
{
    /// Elementwise addition.
    pub fn add(&self, other: &Matrix<T>) -> Matrix<T> {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&x, &y)| x + y)
            .collect();
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }
    
    /// Elementwise subtraction.
    pub fn sub(&self, other: &Matrix<T>) -> Matrix<T> {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let data = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&x, &y)| x - y)
            .collect();
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }
}

/// Standard (naïve) multiplication.
impl<T> Matrix<T>
where
    T: Copy + Default + Add<Output = T> + Mul<Output = T>,
{
    pub fn naive_mul(&self, other: &Matrix<T>) -> Matrix<T> {
        assert_eq!(self.cols, other.rows, "Incompatible dimensions");
        let mut result = Matrix::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = T::default();
                for k in 0..self.cols {
                    sum = sum + self.get(i, k) * other.get(k, j);
                }
                result.set(i, j, sum);
            }
        }
        result
    }
}

/// Improved Strassen multiplication (using an improved formula that reduces additions).
impl<T> Matrix<T>
where
    T: Copy + Default + Add<Output = T> + Sub<Output = T> + Mul<Output = T>,
{
    /// Threshold below which we switch to naive multiplication.
    const THRESHOLD: usize = 64;
    
    /// Strassen multiplication method.
    pub fn mul(&self, other: &Matrix<T>) -> Matrix<T> {
        // For simplicity, assume square matrices with equal dimensions.
        assert_eq!(self.rows, self.cols);
        assert_eq!(other.rows, other.cols);
        assert_eq!(self.cols, other.rows);
        
        let n = self.rows;
        if n <= Self::THRESHOLD {
            return self.naive_mul(other);
        }
        
        // If n is odd, pad to even dimensions.
        let n2 = if n % 2 != 0 { n + 1 } else { n };
        let a = self.pad(n2);
        let b = other.pad(n2);
        
        let new_size = n2 / 2;
        // Split matrices into quadrants.
        let a11 = a.submatrix(0, 0, new_size, new_size);
        let a12 = a.submatrix(0, new_size, new_size, new_size);
        let a21 = a.submatrix(new_size, 0, new_size, new_size);
        let a22 = a.submatrix(new_size, new_size, new_size, new_size);
        
        let b11 = b.submatrix(0, 0, new_size, new_size);
        let b12 = b.submatrix(0, new_size, new_size, new_size);
        let b21 = b.submatrix(new_size, 0, new_size, new_size);
        let b22 = b.submatrix(new_size, new_size, new_size, new_size);
        
        // Improved intermediate products (using the classic Strassen formulas).
        let m1 = (a11.add(&a22)).mul(&b11.add(&b22));
        let m2 = (a21.add(&a22)).mul(&b11);
        let m3 = a11.mul(&b12.sub(&b22));
        let m4 = a22.mul(&b21.sub(&b11));
        let m5 = (a11.add(&a12)).mul(&b22);
        let m6 = (a21.sub(&a11)).mul(&b11.add(&b12));
        let m7 = (a12.sub(&a22)).mul(&b21.add(&b22));
        
        // Combine intermediate products to get quadrants of the result.
        let c11 = m1.add(&m4).sub(&m5).add(&m7);
        let c12 = m3.add(&m5);
        let c21 = m2.add(&m4);
        let c22 = m1.sub(&m2).add(&m3).add(&m6);
        
        // Combine quadrants into a single matrix.
        let c = Matrix::combine(c11, c12, c21, c22);
        // Remove any padding if added.
        c.crop(n, n)
    }
    
    /// Pads the matrix to size new_dim x new_dim.
    fn pad(&self, new_dim: usize) -> Matrix<T> {
        let mut padded = Matrix::new(new_dim, new_dim);
        for i in 0..self.rows {
            for j in 0..self.cols {
                padded.set(i, j, self.get(i, j));
            }
        }
        padded
    }
    
    /// Crops the matrix to dimensions (rows x cols).
    fn crop(&self, rows: usize, cols: usize) -> Matrix<T> {
        let mut cropped = Matrix::new(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                cropped.set(i, j, self.get(i, j));
            }
        }
        cropped
    }
    
    /// Returns a submatrix starting at (row, col) with dimensions (sub_rows x sub_cols).
    fn submatrix(&self, row: usize, col: usize, sub_rows: usize, sub_cols: usize) -> Matrix<T> {
        let mut sub = Matrix::new(sub_rows, sub_cols);
        for i in 0..sub_rows {
            for j in 0..sub_cols {
                sub.set(i, j, self.get(row + i, col + j));
            }
        }
        sub
    }
    
    /// Combines four submatrices into one.
    fn combine(c11: Matrix<T>, c12: Matrix<T>, c21: Matrix<T>, c22: Matrix<T>) -> Matrix<T> {
        let new_rows = c11.rows + c21.rows;
        let new_cols = c11.cols + c12.cols;
        let mut combined = Matrix::new(new_rows, new_cols);
        for i in 0..c11.rows {
            for j in 0..c11.cols {
                combined.set(i, j, c11.get(i, j));
            }
        }
        for i in 0..c12.rows {
            for j in 0..c12.cols {
                combined.set(i, j + c11.cols, c12.get(i, j));
            }
        }
        for i in 0..c21.rows {
            for j in 0..c21.cols {
                combined.set(i + c11.rows, j, c21.get(i, j));
            }
        }
        for i in 0..c22.rows {
            for j in 0..c22.cols {
                combined.set(i + c11.rows, j + c11.cols, c22.get(i, j));
            }
        }
        combined
    }
}