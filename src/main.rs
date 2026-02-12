
use std::{error::Error, fs::File, process::id};

use activation_func::{ActivationFun, Identity, ReLu, SiLU, Sigmoid, Softmax};
use faer::{Mat};
use loss_func::{CrossEntropy, Euclidean, SoftmaxCrossEntropy};
use neural_network::NeuralNetwork;

mod neural_network;
mod activation_func;
mod stoch_optimizer;
mod loss_func;
pub mod layer;

fn main() {
    let train_data = run();

    if let Ok(train_data) = train_data {
        init_neural_net(train_data);
    }
}

type DataFormat = (u8, Vec<u8>);

fn run() -> Result<(Vec<u8>, Vec<Vec<u8>>), Box<dyn Error>> {
    let file_path = "../data/mnist_train.csv";
    let file = File::open(file_path)?;
    let mut rdr = csv::ReaderBuilder::new()
                    .has_headers(false).from_reader(file);

    let mut data: Vec<Vec<u8>> = Vec::new();
    let mut label: Vec<u8> = Vec::new();
    for result in rdr.deserialize() {
        let line: DataFormat = result?;
        label.push(line.0);
        data.push(line.1);
    }
    Ok((label, data))
}

fn init_neural_net(train_data: (Vec<u8>, Vec<Vec<u8>>)) {

    let n = train_data.1[0].len();
    let entire_batch = train_data.1.len().min(200);
    let m = 10;
    let input_data: Mat<f64> = Mat::from_fn(n, entire_batch, |i, j| {
        train_data.1[j][i] as f64
    });
    let data_result: Mat<f64> = Mat::from_fn(m, entire_batch, |i, j| {
        (train_data.0[j] == i as u8) as u8 as f64
    });

    let (in_dim, out_dim) : (usize, usize) = (n, m);

    let loss_func = Box::new(SoftmaxCrossEntropy{});
    let mut neural_network: NeuralNetwork = NeuralNetwork::new(loss_func, 1e-7);

    // let sigmoid = Sigmoid::create();
    let identity = Identity::create();
    let relu = ReLu::create();
    // let silu = SiLU::create();
    // let softmax = Softmax::create();

    neural_network.append_layer(in_dim, Some(&identity));
    neural_network.append_layer(512, Some(&relu));
    neural_network.append_layer(200, Some(&relu));
    neural_network.append_layer(20, Some(&relu));
    neural_network.append_layer(out_dim, Some(&identity));

    // neural_network.print_network();
    neural_network.set_training_data(input_data.clone(), data_result.clone(), true);

    neural_network.train();

    let query1: Mat<f64> = input_data.col(2).as_mat().to_owned();
    println!("({}, {})", query1.nrows(), query1.ncols());

    let result: Mat<f64> = neural_network.predict(query1.as_ref());
    let soft = Softmax{}.func_mat(result.as_ref());
    println!("result: {:?}", soft);
    println!("actual: {:?}", data_result.col(2));

}


