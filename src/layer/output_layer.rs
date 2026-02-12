use faer::{Col, Mat, MatRef};

use crate::activation_func::{ActivationFun, Identity};


pub struct OutputLayer {
    size: usize,
    activation_fun: Box<dyn ActivationFun>
}

impl OutputLayer {

    pub fn new(size: usize) -> Self {
        let activation_fun: Box<dyn ActivationFun> = Box::new(Identity{});
        OutputLayer {
            size,
            activation_fun
        }
    }

    pub fn softmax(&self, input: MatRef<f64>) -> Mat<f64> {
        let n: usize = input.ncols();
        // TODO implement better error handling
        if input.ncols() != 1 {
            return Mat::zeros(0, 0);
        }

        let cumulated: Col<f64> = Col::from_fn(n, |j| input.col(j).sum());
        Mat::from_fn(self.size, n, |i, j| input.get(i, j) / cumulated.get(j))
    }

    pub fn softmax_derivative(&self, input: Mat<f64>) -> Mat<f64> {
        let n: usize = input.ncols();

        let cumulated: Col<f64> = Col::from_fn(n, |j| input.col(j).sum());

        Mat::from_fn(self.size, n, |i, j| {
            let sum: f64 = *cumulated.get(j);
            input.get(i, j) / sum * (1. - input.get(i, j) / sum)
        })
    }

    pub fn get_activation_fun(&self) -> &Box<dyn ActivationFun + 'static> {
        &self.activation_fun
    }

    pub fn get_size(&self) -> usize {
        self.size
    }

}