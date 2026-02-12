use faer::Mat;

pub struct MathFunction<T> {
    function: Box<dyn Fn(Mat<T>, Vec<Mat<T>>) -> Mat<T>>,
    constants: Vec<Mat<T>>
}

impl<T: faer_traits::ComplexField> MathFunction<T> {

    pub fn create(function: impl Fn(Mat<T>, Vec<Mat<T>>) -> Mat<T> + 'static, constants: Vec<Mat<T>>) -> Self {
        let function_box = Box::new(function);

        MathFunction {
            function: function_box,
            constants: constants
        }
    }

    pub fn run(&self, x: Mat<T>) -> Mat<T> {
        (self.function)(x, self.constants.clone())
    }

    pub fn add(&self, f: MathFunction<T>) -> MathFunction<T> {
        // let new_constants: Vec<&'a MathFunction<'a, T>> = self.constants
        //                                                     .into_iter()
        //                                                     .chain(f.constants.into_iter())
        //                                                     .collect::<Vec<&'a MathFunction<'a, T>>>()
        //                                                     .to_vec();
        // let new_constant = <&Vec<MathFunction<T>> as Clone>::clone(&&self.constants);

        Self::create(|x, c| {
            self.run(x) + f.run(x)
        }, f.constants)
    }

}


// f(x)



