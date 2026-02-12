// Implementation of the stochastic optimizer ADAM

use std::usize;

use faer::Mat;

type VMat = Vec<Mat<f64>>;

// TODO give alpha, beta1/2 meaningful names
pub struct StochasticOpt {
    alpha: f64,
    beta_1: f64,
    beta_2: f64,
    eps: f64,
    mom_m: VMat,
    mom_v: VMat,
    t: usize,
    stop: f64,
}


impl StochasticOpt {
    
    pub fn new(dims: Vec<(usize, usize)>, alpha: f64, beta_1: f64, beta_2: f64, eps: f64, stop: f64) -> Self {


        let mut mom_m: VMat = vec![];
        let mut mom_v: VMat = vec![];

        println!("stoch opt dims: {:?}", dims);

        for (rows, cols) in &dims {
            mom_m.push(Mat::zeros(*rows, *cols));
            mom_v.push(Mat::zeros(*rows, *cols));
        }

        let t: usize = 0;
        
        StochasticOpt{
            alpha,
            beta_1,
            beta_2,
            eps,
            mom_m,
            mom_v,
            t,
            stop
        }
    }
    
    pub fn next_step(&mut self, theta_vec: VMat, gradient: VMat) -> Result<VMat, VMat> {
        
        let mut curr_theta: VMat = theta_vec.iter().map(|m| m.cloned()).collect();

        self.t += 1;

        // TODO check that lengths of all vectors align
        for i in 0..self.mom_m.len() {
            // Full gradient for layer i
            let g = &gradient[i];

            // Update biased first moment estimate
            self.mom_m[i] = self.beta_1 * &self.mom_m[i] + (1. - self.beta_1) * g.clone();
            // Update biased second moment estimate
            self.mom_v[i] = self.beta_2 * &self.mom_v[i] + (1. - self.beta_2) * g.clone();

            // Compute bias-corrected estimates
            let m_hat = &self.mom_m[i] / (1. - self.beta_1.powf(self.t as f64));
            let v_hat = &self.mom_v[i] / (1. - self.beta_2.powf(self.t as f64));

            // Update parameters
            let (m, n) = (curr_theta[i].nrows(), curr_theta[i].ncols());

            let theta = Mat::from_fn(m, n, |j, k| {
                let divisor = v_hat.get(j, k) + self.eps;
                let div = self.alpha * m_hat.get(j, k) / divisor;
                curr_theta[i].get(j, k) - div
            });
            
            curr_theta[i] = theta;
        }

        let convergence = dist(&theta_vec, &curr_theta);
        println!("weight convergence: {}", convergence);

        if convergence > self.stop * 1e-2 && self.t < 1e6 as usize {
            return Err(curr_theta);
        }

        Ok(curr_theta)
    }

}

fn dist(m1: &VMat, m2: &VMat) -> f64 {
    let mut d: f64 = 0.;
    for (v1, v2) in m1.into_iter().zip(m2.into_iter()) {
        d = d.max((v1 - v2).norm_max());
    }
    d
}