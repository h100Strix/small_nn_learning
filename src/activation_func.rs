use faer::{Col, Mat, MatRef};

pub trait ActivationFun {
    fn func(&self, x: f64) -> f64;
    fn func_mat(&self, v: MatRef<f64>) -> Mat<f64>;
    fn derivative(&self, x: f64) -> f64;
    fn gradient(&self, x: MatRef<f64>) -> Mat<f64>;
    fn jacobian(&self, x: MatRef<f64>) -> Col<Mat<f64>>;
    fn is_pdist(&self) -> bool;
    fn create() -> Box<dyn ActivationFun> where Self: Sized;
    fn to_string(&self) -> String;
}

pub struct ReLu {}

impl ActivationFun for ReLu {

    fn func(&self, x: f64) -> f64 {
        if x > 0. {
            return x;
        }
        0.
    }

    fn func_mat(&self, v: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(v, |x| self.func(x))
    }

    fn derivative(&self, x: f64) -> f64 {
        if x > 0. {
            return 1.;
        }
        0.
    }

    fn gradient(&self, v: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(v, |x| self.derivative(x))
    }

    fn jacobian(&self, x: MatRef<f64>) -> Col<Mat<f64>> {
        let (m, n): (usize, usize) = (x.nrows(), x.ncols());
        Col::from_fn(n, |k| {
            Mat::from_fn(m, m, |i, j| {
                if i == j {
                    return self.derivative(*x.get(i, k));
                }
                0.
            })
        })
    }

    fn is_pdist(&self) -> bool {
        false
    }

    fn create() -> Box<dyn ActivationFun> where Self: Sized {
        Box::new(Self{})
    }

    fn to_string(&self) -> String {
        String::from("ReLu")
    }
}

pub struct Sigmoid {}

impl ActivationFun for Sigmoid {

    fn func(&self, x: f64) -> f64 {
        1. / (1. + f64::exp(-x))
    }

    fn func_mat(&self, v: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(v, |x| self.func(x))
    }

    fn derivative(&self, x: f64) -> f64 {
        f64::exp(-x) / (1. + f64::exp(-x)).powf(2.)
    }

    fn gradient(&self, v: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(v, |x| self.derivative(x))
    }

    fn jacobian(&self, x: MatRef<f64>) -> Col<Mat<f64>> {
        let (m, n): (usize, usize) = (x.nrows(), x.ncols());
        Col::from_fn(n, |k| {
            Mat::from_fn(m, m, |i, j| {
                if i == j {
                    return self.derivative(*x.get(i, k));
                }
                0.
            })
        })
    }

    fn is_pdist(&self) -> bool {
        false
    }

    fn create() -> Box<dyn ActivationFun> where Self: Sized {
        Box::new(Self{})
    }

    fn to_string(&self) -> String {
        String::from("Sigmoid")
    }
}

pub struct Identity {}

impl ActivationFun for Identity {
    
    fn func(&self, x: f64) -> f64 {
        x
    }

    fn func_mat(&self, v: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(v, |x| self.func(x))
    }

    fn derivative(&self, _: f64) -> f64 {
        1.
    }

    fn gradient(&self, v: MatRef<f64>) -> Mat<f64> {
        Mat::ones(v.nrows(), v.ncols())
    }

    fn jacobian(&self, x: MatRef<f64>) -> Col<Mat<f64>> {
        let (m, n): (usize, usize) = (x.nrows(), x.ncols());
        Col::from_fn(n, |k| {
            Mat::from_fn(m, m, |i, j| {
                if i == j {
                    return self.derivative(*x.get(i, k));
                }
                0.
            })
        })
    }

    fn is_pdist(&self) -> bool {
        false
    }

    fn create() -> Box<dyn ActivationFun> where Self: Sized {
        Box::new(Self{})
    }

    fn to_string(&self) -> String {
        String::from("Identity")
    }
}

pub struct Softmax {}

impl ActivationFun for Softmax {

    fn func(&self, _x: f64) -> f64 {
        1.
    }

    fn func_mat(&self, v: MatRef<f64>) -> Mat<f64> {
        let (m, n): (usize, usize) = (v.nrows(), v.ncols());
        // TODO implement better error handling
        if v.ncols() < 1 {
            return Mat::zeros(0, 0);
        }

        let col_m: Col<f64> = Col::from_fn(n, |j| {
            if let Some(m) = v.col(j).max() {
                return m;
            }
            0.
        });

        let cumulated: Col<f64> = Col::from_fn(n, |j| {
            v.col(j).iter().map(|x| f64::exp(*x - col_m.get(j))).sum()
        });
        Mat::from_fn(m, n, |i, j| {
            f64::exp(*v.get(i, j) - col_m.get(j)) / cumulated.get(j)
        })
    }

    fn derivative(&self, _x: f64) -> f64 {
        0.
    }

    fn gradient(&self, x: MatRef<f64>) -> Mat<f64> {
        let (m, n): (usize, usize) = (x.nrows(), x.ncols());
        let p_dist = self.func_mat(x);
        Mat::from_fn(m, n, |i, j| {
            p_dist.get(i, j) * (1. - p_dist.get(i, j))
        })
    }

    fn jacobian(&self, x: MatRef<f64>) -> Col<Mat<f64>> {
        let (m, n): (usize, usize) = (x.nrows(), x.ncols());
        let p_dist = self.func_mat(x);
        Col::from_fn(n, |k| {
            Mat::from_fn(m, m, |i, j| {
                p_dist.get(i, k) * ((i == j) as u8 as f64 - p_dist.get(j, k))
            })
        })
    }

    fn is_pdist(&self) -> bool {
        true
    }

    fn create() -> Box<dyn ActivationFun> where Self: Sized {
        Box::new(Self{})
    }

    fn to_string(&self) -> String {
        String::from("Softmax")
    }
}

pub struct SiLU {}

impl ActivationFun for SiLU {
    fn func(&self, x: f64) -> f64 {
        let sigmoid = 1. / (1. + f64::exp(-x));
        x * sigmoid
    }

    fn func_mat(&self, v: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(v, |x| self.func(x))
    }

    fn derivative(&self, x: f64) -> f64 {
        let sigmoid = 1. / (1. + f64::exp(-x));
        let sig_deriv = sigmoid * (1. - sigmoid);
        x * sig_deriv + sigmoid
    }

    fn gradient(&self, x: MatRef<f64>) -> Mat<f64> {
        apply_to_mat(x, |y| self.derivative(y))
    }

    fn jacobian(&self, x: MatRef<f64>) -> Col<Mat<f64>> {
        let (m, n): (usize, usize) = (x.nrows(), x.ncols());
        Col::from_fn(n, |k| {
            Mat::from_fn(m, m, |i, j| {
                if i == j {
                    return self.derivative(*x.get(i, k));
                }
                0.
            })
        })
    }

    fn is_pdist(&self) -> bool {
       false
    }

    fn create() -> Box<dyn ActivationFun> where Self: Sized {
        Box::new(Self{})
    }

    fn to_string(&self) -> String {
        "SiLU".to_string()
    }
}

// The helper function takes a matrix and a boxed closure (function) from f64 to f64.
fn apply_to_mat<F>(v: MatRef<f64>, fun: F) -> Mat<f64>
where F: Fn(f64) -> f64 {
    let m: usize = v.nrows();
    let n: usize = v.ncols();
    Mat::from_fn(m, n, |i, j| {
        if !v.get(i, j).is_nan() && fun(*v.get(i, j)).is_nan() {
            println!("produces nan: {}", v.get(i, j));
        }
        fun(*v.get(i, j))
    })
}