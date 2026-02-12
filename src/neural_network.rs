// This file defines the NeuralNetwork struct, which represents a simple feedforward neural network.
// It provides functionality for constructing the network layers, setting training data, performing predictions,
// training via backpropagation, and managing the loss function. This is part of a small neural network project
// implemented in Rust.

use core::f64;
use std::vec;

use crate::activation_func;
use crate::loss_func::Euclidean;
use crate::{activation_func::ActivationFun, layer::Layer, loss_func::LossFunc};
use crate::stoch_optimizer::StochasticOpt;
use faer::{stats, Mat, MatRef};

/// Represents a simple feedforward neural network with layers, training data, and a loss function.
pub struct NeuralNetwork<'a> {
    layers: Vec<Layer<'a>>,
    data_input: Mat<f64>,
    data_result: Mat<f64>,
    loss_func: Box<dyn LossFunc>,
    stop: f64
}

impl<'a> NeuralNetwork<'a> {

    /// Creates a new empty NeuralNetwork with default loss function (CrossEntropy).
    pub fn new(loss_func: Box<dyn LossFunc>, tolerance: f64) -> Self {
        let layers: Vec<Layer> = Vec::new();
        let data_input: Mat<f64> = Mat::new();
        let data_result: Mat<f64> = Mat::new();
        let stop = tolerance;
        
        NeuralNetwork {
            layers,
            data_input,
            data_result,
            loss_func,
            stop
        }
    }

    /// Appends a new layer to the network with the given size and optional activation function.
    pub fn append_layer(&mut self, size: usize, activation_fun: Option<&'a Box<dyn ActivationFun>>) {
        let new_layer: Layer = Layer::new(size, activation_fun, self.layers.last());
        self.layers.push(new_layer);
    }

    /// Sets the training data inputs and expected results.
    pub fn set_training_data(&mut self, data_input: Mat<f64>, data_result: Mat<f64>, normalize_input: bool) {
        self.data_input = match normalize_input {
            true => {
                let stats: Vec<(f64, f64)> = data_input.col_iter().map(|c| {
                    let n = c.nrows() as f64;
                    let ev = c.sum() / n;
                    let var = c.iter().map(|x| (x-ev).powf(2.)).sum::<f64>() / n;
                    (ev, var)

                }).collect();
                
                Mat::from_fn(data_input.nrows(), data_input.ncols(), |i, j| {
                    (data_input.get(i, j) - stats[j].0) / stats[j].1
                })
            },
            false => data_input
        };
        println!("normalized input: {}", self.data_input.norm_l1());
        self.data_result = data_result;
    }

    /// Performs a prediction on the given input by forward propagating through the network.
    pub fn predict(&self, input: MatRef<f64>) -> Mat<f64> {
        let res = self.calc_forward(input);//self.calc_predict(input);
        if let Some(result) = res.1.last() {
            return result.clone();
        }
        Mat::zeros(0, 0)
    }

    /// Trains the neural network using backpropagation and stochastic optimization.
    pub fn train(&mut self) {
        // Check if training input data has valid dimensions
        let input_dims = (self.data_input.nrows(), self.data_input.ncols());
        if input_dims.0 <= 0 || input_dims.1 <= 0 {
            println!("Training input data is of dimension: {:?}", input_dims);
            return;
        }
        
        // Check if training result data has valid dimensions
        let result_dims = (self.data_input.nrows(), self.data_input.ncols());
        if result_dims.0 <= 0 || result_dims.1 <= 0 {
            println!("Training result data is of dimension: {:?}", result_dims);
            return;
        }

        println!("Start training");

        // Initialize hyperparameters for the optimizer
        let alpha: f64 = 0.0001;
        let beta_1: f64 = 0.9;
        let beta_2: f64 = 0.999;
        let eps: f64 = 1e-8;

        // Collect dimensions of all layers to configure the optimizer
        let dims: Vec<(usize, usize)> = self.layers.iter()
                                        .filter(|l| !l.get_weights().is_none())
                                        .map(|l| l.get_dim()).collect();

        // Create a stochastic optimizer with the specified hyperparameters
        let optimizer: StochasticOpt = StochasticOpt::new(dims, alpha, beta_1, beta_2, eps, self.stop);

        // Perform backpropagation to update weights
        self.back_propagation(optimizer);

    }

    /// Performs backpropagation using the optimizer to update network weights based on gradients.
    fn back_propagation(&mut self, mut optimizer: StochasticOpt) {

        let x: MatRef<f64> = self.data_input.as_ref();
        let expected: MatRef<f64> = self.data_result.as_ref();

        let mut has_converged: bool = false;
        let mut prev_loss = f64::MAX;
        let max_iterations = 1e8 as usize;
        let mut iterations: usize = 0;
        let mut activations = self.calc_forward(x);

        while !has_converged && iterations < max_iterations {
            // Calculate the gradients for the current input and expected output
            // TODO give the calculated activations below to the calc_gradient
            if let Some(gradient) = self.calc_gradient(x, expected, activations.clone()) {
                // Extract current weights from all layers
                let theta: Vec<Mat<f64>> = self.layers.iter().filter(|l| !l.get_weights().is_none()).map(|l| {
                    if let Some(weights) = l.get_weights() {
                        return weights.to_owned();
                    }
                    Mat::zeros(0, 0)
                }).collect();

                // Compute the next step weights using the optimizer
                let theta_result: Result<Vec<Mat<f64>>, Vec<Mat<f64>>> = optimizer.next_step(theta, gradient);

                // If optimizer returns new weights (Err variant), update layers accordingly
                let new_theta = match theta_result {
                    Ok(new_theta) => {
                        has_converged = true;
                        new_theta
                    },
                    Err(new_theta) => new_theta
                };

                for i in 1..self.layers.len() {
                    self.layers[i].update_weights(new_theta[i - 1].clone());
                }

                activations = self.calc_forward(x);
                let prediction = activations.1.last().unwrap();
                let expected = self.data_result.as_ref();
                let loss = self.loss_func.loss(prediction.as_ref(), expected);
                let loss_sum = loss.sum();
                println!("{iterations} | loss: {:?}", loss_sum / loss.ncols() as f64);

                let loss_euclidean = Euclidean{}.loss(prediction.as_ref(), expected);
                println!("{iterations} | loss_eu: {:?}", loss_euclidean.sum() / loss_euclidean.ncols() as f64);

                let loss_delta = prev_loss - loss_sum;
                println!("loss delta: {}", loss_delta);

                if (prev_loss - loss_sum).abs() < self.stop || loss_sum.is_nan() {
                    has_converged = true
                }
                prev_loss = loss_sum;
            }
            iterations += 1;
        }
        
    }

    /// Performs a forward pass and returns the weighted inputs (zs) and activations for each layer.
    fn calc_forward(&self, input: MatRef<f64>) -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
        let mut zs: Vec<Mat<f64>> = Vec::new();
        let mut activations: Vec<Mat<f64>> = Vec::new();
        let mut a = input.to_owned();
        for layer in &self.layers {
            // Weighted input
            let z = if let Some(w) = layer.get_weights() {
                w * &a
            } else {
                a.clone()
            };
            zs.push(z.clone());
            // Activation
            a = if let Some(act_fun) = layer.get_activation_fun() {
                act_fun.func_mat(z.as_ref())
            } else {
                z.clone()
            };
            activations.push(a.clone());
        }
        (zs, activations)
    }

    /// Computes gradients of the loss with respect to each layer’s weights via backpropagation.
    /// Returns a vector of gradients, one for each layer with weights (excluding input).
    fn calc_gradient(&self, x: MatRef<f64>, expected: MatRef<f64>, forward: (Vec<Mat<f64>>, Vec<Mat<f64>>)) -> Option<Vec<Mat<f64>>> {
        let (zs, activations) = forward;
        let num_layers = self.layers.len();
        if num_layers == 0 {
            return None;
        }

        let mut nabla_w: Vec<Mat<f64>> = Vec::new();

        // Output layer delta
        let mut delta = self.loss_func.gradient(
            activations.last().unwrap().as_ref(),
            expected,
        );
        // Only apply elementwise activation gradient if loss requires raw pre-activation derivative
        if self.loss_func.needs_pdist() {
            if let Some(act_fun) = self.layers[num_layers - 1].get_activation_fun() {
                let grad_act = act_fun.gradient(zs.last().unwrap().as_ref());
                delta = Mat::from_fn(delta.nrows(), delta.ncols(), |i, j| {
                    delta.get(i, j) * grad_act.get(i, j)
                });
            }
        }
        // Gradient for last layer weights (if it has weights)
        if let Some(_) = self.layers[num_layers - 1].get_weights() {
            let a_prev = if num_layers > 1 {
                activations[num_layers - 2].clone()
            } else {
                x.to_owned()
            };
            let grad_out = &delta * &a_prev.transpose();
            nabla_w.push(grad_out);
        }

        // Backpropagate through previous layers
        for l in (1..num_layers).rev() {
            // Propagate delta backwards through weights and activation
            if let Some(w) = self.layers[l].get_weights() {
                delta = w.transpose() * &delta;
            }
            if let Some(act_fun) = self.layers[l - 1].get_activation_fun() {
                if act_fun.is_pdist() {
                    let jacobian = act_fun.jacobian(zs[l-1].as_ref());
                    let (m, batch) = (delta.nrows(), delta.ncols());
                    let mut new_delta = Mat::zeros(m, batch);
                    for j in 0..batch {
                        let delta_j = delta.col(j);
                        let jacobian_j = jacobian.get(j);
                        let out = jacobian_j * &delta_j;
                        for k in 0..m {
                            new_delta[(k, j)] = out[k];
                        }
                    }
                    delta = new_delta;
                } else {
                    let grad_act = act_fun.gradient(zs[l - 1].as_ref());
                    delta = Mat::from_fn(delta.nrows(), delta.ncols(), |i, j| {
                        delta.get(i, j) * grad_act.get(i, j)
                    });
                }
            }
            // If this layer (l-1) has weights, compute its gradient and insert at the front
            if let Some(_) = self.layers[l - 1].get_weights() {
                let a_prev = if l > 1 {
                    activations[l - 2].clone()
                } else {
                    x.to_owned()
                };
                let grad = &delta * &a_prev.transpose();
                nabla_w.insert(0, grad);
            }
        }
        Some(nabla_w)
    }

    /// Checks if the last layer of the network produces a probability distribution output.
    fn has_pdist_output(&self) -> bool {
        if let Some(layer) = self.layers.last() {
            return match layer.get_activation_fun() {
                Some(act_fun) => act_fun.is_pdist(),
                None => false
            };
        }
        false
    }

    /// Performs forward propagation through the network layers to compute activations.
    fn calc_predict(&self, input: MatRef<f64>) -> Vec<Mat<f64>> {
        // Check if loss function requires probability distribution and if the output layer satisfies that
        if self.loss_func.needs_pdist() && !self.has_pdist_output() {
            println!("The selected loss function needs to a probability distribution as an input.
            \nUse f.e.e Softmax as the activation function of the last layer");
            return vec![Mat::zeros(0, 0)]
        }
    
        if self.layers.len() > 0 {

            let mut result: Mat<f64> = input.to_owned();
            let mut idx: usize = 0;
            let mut results: Vec<Mat<f64>> = Vec::new();
            
            // Iterate over each layer, apply weights and activation functions
            for layer in &self.layers {
    
                let weights_opt: Option<MatRef<f64>> = layer.get_weights();
                let activation_option = layer.get_activation_fun();
                if let Some(weights) = weights_opt {
                    result = weights * result;
                } else if idx > 0 {
                    println!("There was an error in the creation of weights");
                    return vec![Mat::zeros(0, 0)];
                }
                
                if let Some(activation_func) = activation_option {
                    // println!("pre_act: {:?}", result.col(0));
                    result = activation_func.func_mat(result.as_ref());
                    // println!("post_act: {:?}", result.col(0));
                };
                
                results.push(result.clone());
                idx += 1;
            }
            return results;
        }
        println!("The network has only {} layers", self.layers.len());
        vec![Mat::zeros(0, 0)]
    }

    pub fn print_network(&self) {
        println!("---- Network ----");
        for layer in &self.layers {
            if let Some(weights) = layer.get_weights() {
                println!("{:?}", weights);
            }
            if let Some(activation_func) = layer.get_activation_fun() {
                println!("{:?}", activation_func.to_string());
            }
        }
        println!("-----------------");
    }

}

#[cfg(test)]
mod tests {
    use crate::{NeuralNetwork, layer::Layer};
    use crate::activation_func::{ActivationFun, Identity, Sigmoid};
    use crate::loss_func::SoftmaxCrossEntropy;
    use faer::{mat, zip, Mat, MatRef};

    #[test]
    fn gradient_check_linear_softmax_ce() {
        // 1) Build a 2→2 network, no hidden layer:
        let mut net = NeuralNetwork::new(Box::new(SoftmaxCrossEntropy{}), 1e-12);
        let identity: Box<dyn ActivationFun> = Identity::create();
        net.append_layer(2, None);         // input
        net.append_layer(2, Some(&identity)); // linear output

        // 2) One sample (2×1) and one-hot target:
        let x = mat![[0.7], [-1.3]];
        let y = mat![[1.0], [0.0]];

        // 3) Extract the single weight matrix:
        let w = net.layers[1].get_weights().unwrap().clone().to_owned();

        // 4) Compute analytic gradient:
        let (zs, activs) = net.calc_forward(x.as_ref());
        let analytic = net.calc_gradient(x.as_ref(), y.as_ref(), (zs, activs)).unwrap();
        let a_grad = &analytic[0]; // only one layer

        // 5) Numeric gradient via finite differences:
        let eps = 1e-5;
        let mut num_grad = Mat::zeros(w.nrows(), w.ncols());
        for i in 0..w.nrows() {
            for j in 0..w.ncols() {
                // perturb
                let mut w_plus = w.clone();
                let mut w_minus = w.clone();
                w_plus[(i,j)] += eps;
                w_minus[(i,j)] -= eps;

                // set perturbed weights
                net.layers[1].update_weights(w_plus.clone());
                let loss_plus = net.loss_func.loss(net.predict(x.as_ref()).as_ref(), y.as_ref()).sum();
                net.layers[1].update_weights(w_minus.clone());
                let loss_minus = net.loss_func.loss(net.predict(x.as_ref()).as_ref(), y.as_ref()).sum();

                // restore
                net.layers[1].update_weights(w.to_owned().clone());

                let g = (loss_plus - loss_minus) / (2.0 * eps);
                num_grad[(i,j)] = g;
            }
        }

        // 6) Compare
        let mut err = 0.;
        for i in 0..w.nrows() {
            for j in 0..w.ncols() {
                let diff = a_grad[(i,j)] - num_grad[(i,j)];
                err += diff*diff;
            }
        }
        let error = err.sqrt();
        println!("Linear layer grad error = {}", error);
        assert!(error < 1e-6, "Gradient check failed: error={}", error);
    }

    fn set_weights(net: &mut NeuralNetwork, ws: &Vec<Mat<f64>>) {
        let mut idx = 0;
        for layer in net.layers.iter_mut() {
            if layer.get_weights().is_some() {
                layer.update_weights(ws[idx].clone());
                idx += 1;
            }
        }
    }

    #[test]
    fn gradient_check() {
        // Set up a tiny network: input size 2, hidden layer size 3 with Sigmoid, output size 2 with Softmax
        let sigmoid: Box<dyn crate::activation_func::ActivationFun> = Sigmoid::create();
        let identity: Box<dyn crate::activation_func::ActivationFun> = Identity::create();
        let mut net = NeuralNetwork::new(Box::new(SoftmaxCrossEntropy{}), 1e-12);
        net.append_layer(2, None); // Input layer (no weights)
        net.append_layer(3, Some(&sigmoid));
        net.append_layer(2, Some(&identity));

        // Single data sample: input 2×1, target 2×1 (one-hot)
        let x = Mat::from_fn(2, 1, |i, _| if i == 0 { 0.5 } else { -1.2 });
        let y = Mat::from_fn(2, 1, |i, _| if i == 1 { 1.0 } else { 0.0 });
        net.set_training_data(x.clone(), y.clone(), true);

        // Extract weights for each layer (skip input layer)
        let weights: Vec<Mat<f64>> = net.layers.iter()
            .filter(|l| l.get_weights().is_some())
            .map(|l| l.get_weights().unwrap().to_owned())
            .collect();

        // Compute analytic gradients
        let activ = net.calc_forward(x.as_ref());
        let analytic = net.calc_gradient(x.as_ref(), y.as_ref(), activ.clone()).unwrap();

        // Compute numeric gradients by finite differences
        let eps = 1e-5;
        let mut numeric: Vec<Mat<f64>> = Vec::new();


        for (l, w) in weights.iter().enumerate() {
            let mut num_grad = Mat::zeros(w.nrows(), w.ncols());
            for i in 0..w.nrows() {
                for j in 0..w.ncols() {
                    let mut w_plus = w.clone();
                    let mut w_minus = w.clone();
                    *w_plus.get_mut(i, j) += eps;
                    *w_minus.get_mut(i, j) -= eps;

                    // Set perturbed weights
                    let mut ws_plus = weights.clone();
                    let mut ws_minus = weights.clone();
                    ws_plus[l] = w_plus;
                    ws_minus[l] = w_minus;
                    set_weights(&mut net, &ws_plus);
                    let y_pred_plus = net.predict(x.as_ref());
                    let loss_plus = net.loss_func.loss(y_pred_plus.as_ref(), y.as_ref()).sum();
                    set_weights(&mut net, &ws_minus);
                    let y_pred_minus = net.predict(x.as_ref());
                    let loss_minus = net.loss_func.loss(y_pred_minus.as_ref(), y.as_ref()).sum();
                    // Restore original weights after
                    set_weights(&mut net, &weights);
                    let grad = (loss_plus - loss_minus) / (2.0 * eps);
                    *num_grad.get_mut(i, j) = grad;
                }
            }
            numeric.push(num_grad);
        }

        // Compare analytic and numeric gradients
        for (l, (a, n)) in analytic.iter().zip(numeric.iter()).enumerate() {
            let mut err = 0.0;
            let mut norm = 0.0;
            for i in 0..a.nrows() {
                for j in 0..a.ncols() {
                    let diff = a.get(i, j) - n.get(i, j);
                    err += diff * diff;
                    norm += n.get(i, j) * n.get(i, j);
                }
            }
            let error = err.sqrt();
            assert!(error < 1e-4, "Layer {} grad error = {}", l, error);
        }
    }
}