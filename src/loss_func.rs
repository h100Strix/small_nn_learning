use core::f64;

use faer::{unzip, Col, ColRef, Mat, MatRef, Row};
use faer::zip;

use crate::activation_func::{ActivationFun, Softmax};

pub trait LossFunc {
    fn loss(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Row<f64>;
    fn gradient(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Mat<f64>;
    fn needs_pdist(&self) -> bool;
}

pub struct Euclidean {}

impl LossFunc for Euclidean {

    fn loss(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Row<f64> {
        let n: usize = result.ncols();
        Row::from_fn(n, |j| {
            let exp_col: ColRef<'_, f64> = expected.col(j);
            let res_col: ColRef<'_, f64> = result.col(j);
            (exp_col - res_col).norm_l2()
        })
    }

    fn gradient(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Mat<f64> {
        let m = result.nrows();
        let n = result.ncols();
        Mat::from_fn(m, n, |i, j| {
            // diff and its norm for sample j
            let diff = result.get(i,j) - expected.get(i,j);
            let norm = (0..m)
                .map(|k| {
                    let d = result.get(k,j) - expected.get(k,j);
                    d*d
                })
                .sum::<f64>()
                .sqrt().max(1e-12);
            diff / norm
        })
    }

    fn needs_pdist(&self) -> bool {
        false
    }
}

pub struct CrossEntropy {}

impl LossFunc for CrossEntropy {
    // apply softmax previously here
    // https://shivammehta25.github.io/posts/deriving-categorical-cross-entropy-and-softmax/
    fn loss(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Row<f64> {

        // let n: usize = result.ncols();
        // if n != expected.ncols() {
        //     println!("{:?}", "Error in the calculation of prediction. | at cross entropy")
        // }

        // let mut res_adj = result.to_owned();

        // if result.min().unwrap() <= 0. {
        //     res_adj = Mat::from_fn(result.nrows(), result.ncols(), |i ,j| {
        //         result.get(i, j).max(f64::EPSILON)
        //     });
        //     res_adj = Softmax{}.func_mat(res_adj.as_ref())
        // }

        // let mut res_col_iter = res_adj.col_iter();
        // let mut exp_col_iter = expected.col_iter();


        
        // Row::from_fn(n, |_| {
        //     let r_col = res_col_iter.next().unwrap();
        //     let e_col = exp_col_iter.next().unwrap();
        //     -zip!(&e_col, &r_col).map(|unzip!(e, r)| {
        //         *e * f64::ln(*r)
        //     }).sum()
        // })
        let eps = f64::EPSILON;
        let n = result.ncols();
        Row::from_fn(n, |j| {
            let r_col = result.col(j);
            let e_col = expected.col(j);
            // sum -y_i * log(clamp(p_i, eps, 1-eps))
            zip!(&e_col, &r_col)
                .map(|unzip!(e, r)| *e * -f64::ln(r.max(eps).min(1.0 - eps)))
                .sum()
        })
    }

    fn gradient(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Mat<f64> {
        let dim_res: (usize, usize) = (result.nrows(), result.ncols());
        let dim_exp: (usize, usize) = (expected.nrows(), expected.ncols());

        if dim_res != dim_exp {
            println!("The dimension of the last layer does not match the dimension of the data | gradient cross-entropy");
            println!("(dim_res, dim_exp): {:?}", (dim_res, dim_exp));
            return Mat::zeros(0, 0);
        }

        Mat::from_fn(dim_exp.0, dim_exp.1, |i, j| {
            // let eps = 1e-12;
            // -expected.get(i, j) / result.get(i, j).max(eps)
            let eps = f64::EPSILON;
            let p = result.get(i, j).max(eps).min(1.0 - eps);
            -expected.get(i, j) / p
        })
    }

    fn needs_pdist(&self) -> bool {
        true
    }
}

pub struct SoftmaxCrossEntropy {}


impl LossFunc for SoftmaxCrossEntropy {
    fn loss(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Row<f64> {
        // result here are raw logits; expected is one-hot or probability distribution
        let m = result.nrows();
        let n = result.ncols();
        Row::from_fn(n, |j| {
            // extract column of logits
            let z_col = result.col(j);
            // for numerical stability, shift by max
            let max_z = z_col.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum_exp = z_col.iter()
                .map(|&z| (z - max_z).exp())
                .sum::<f64>();
            let logsumexp = max_z + sum_exp.ln();
            
            // cross-entropy: sum_i y_i * (logsumexp - z_i)
            zip!(&expected.col(j), &z_col)
                .map(|unzip!(e, z)| *e * (logsumexp - z))
                .sum()
        })
    }

    fn gradient(&self, result: MatRef<f64>, expected: MatRef<f64>) -> Mat<f64> {
        // gradient = softmax(logits) - expected
        let probs = Softmax {}.func_mat(result);
        let m = probs.nrows();
        let n = probs.ncols();
        Mat::from_fn(m, n, |i, j| {
            probs.get(i, j) - expected.get(i, j)
        })
    }

    fn needs_pdist(&self) -> bool {
        false
    }
}