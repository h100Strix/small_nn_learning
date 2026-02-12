use faer::Mat;

pub struct InputLayer {
    size: usize,
}


impl InputLayer {

    pub fn new(size: usize) -> Self {
        InputLayer {
            size,
        }
    }

    pub fn create_weights(&self, next_layer: usize) -> Mat<f64> {
        Mat::full(next_layer, self.size, 1.)
    }
    
    pub fn set_size(&mut self, size: usize) {
        self.size = size;
    }

    pub fn get_size(&self) -> usize {
        self.size
    }
}

