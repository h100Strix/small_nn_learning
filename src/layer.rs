use faer::{Mat, MatRef};
use probability::{prelude::{Sample, Uniform}, source::Xorshift128Plus};

use crate::activation_func::ActivationFun;

pub mod input_layer;
pub mod output_layer;

pub struct Layer<'a> {
    size: usize,
    weights: Option<Mat<f64>>,
    activation_fun: Option<&'a Box<dyn ActivationFun>>,
}

impl<'a> Layer<'a> {

    pub fn new(size: usize, activation_fun: Option<&'a Box<dyn ActivationFun>>, prev_layer: Option<&Layer>) -> Self {
        
        let weights: Option<Mat<f64>> = match prev_layer {
            Some(layer) => {
                let n: usize = layer.get_size();
                // Some(Mat::<f64>::ones(size, n))
                let limit = (6.0f64 / (size + n) as f64).sqrt();
                let uniform = Uniform::new(-limit, limit);
                let mut source = Xorshift128Plus::new([918072, 51723]);
                Some(Mat::from_fn(size, n, |_, _| {
                    uniform.sample(&mut source)
                }))
            },
            None => None
        };

        Layer {
            size,
            weights,
            activation_fun,
        }
    }

    pub fn update_weights(&mut self, weights: Mat<f64>) {
        self.weights = Some(weights)
    }

    pub fn set_size(&mut self, size: usize) {
        self.size = size;
    }

    pub fn get_activation_fun(&self) -> Option<&Box<dyn ActivationFun>> {
        self.activation_fun
    }

    pub fn get_weights(&self) -> Option<MatRef<'_, f64>> {
        match &self.weights {
            Some(matrix) => Some(matrix.as_ref()),
            None => None
        }
    }

    pub fn get_dim(&self) -> (usize, usize) {
        if let Some(weights) = &self.weights {
            return (weights.nrows(), weights.ncols());
        }
        (0, 0)
    }

    pub fn get_size(&self) -> usize {
        self.size
    }
}
