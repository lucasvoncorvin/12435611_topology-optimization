# Assignment 2

## Changes to original plan

Originally, I planned replicate the results from [1] to use thme as a baseline, but it turned out quite cumbersome, computationaly intensive, and the paper, did not actually provide all the necessary details to fully reproduce their results. I reached out to the authors, but did not receive a response (yet). Furthermore, while trying to handle a big data set on my compute with almost no free memory, I came up with a preprocessing step (see [Model](#model) chapter) to reduce the memory footprint. However, this preprocessing step actually made my model already much better in the metrics I was evaluating, than the actual model I was trying to replicate. So I decided to focus on improving my own model instead of losing time trying to replicate the model from the paper. 

## Evaluation

My evaluations are mainly based on comparing my results with the results from [1]. I will focus on key metrics such as compliance, volume fraction, and material density to assess the quality of the predicted structures. The paper reports 5 models of different sizes. My models are relatively small due to available computational resources and time constraints. I will therefore compare my results primarily with the smallest model "Tiny", which had roughly 5 million parameters and is the most comparable in terms of size.

### Compliance

The point of strucutural topology optimization as it is done in this project is to maximize the stiffness of a structure while sticking to a given material budget, represented by the volume fraction of material used. The main factor for usability is the structural integratiy, therefore, to evaluate the model prediction for the structure, I will compute the compliance (the inverse of stiffness) of the predicted structure and compare it to the compliance of the ground truth structure. 

The compliance is computed by the [`compliance` function](../src/eval.py#L92), which uses the same `topoptlab` finite element routines used during [dataset generation](../data/generate_data.py#L293) and applies the SIMP stiffness penalization to the densities. (I will describe this in detail in the final report)

**Target**

The authors of the paper [1] state an achieved average compliance error of 4.75% and a median compliance error of 1.55% for their "Tiny" model (~5M parameters), which serves as a benchmark for comparison. The goal is not to beat this value, since this might be unrealistic for the scope of this project. However, I will aim get reasonably close to these values with my smaller models. I decided on the following values:

| Metric | Target Value |
|--------|--------------|
| Average Compliance Error | <= 5% |
| Median Compliance Error | <=2% |


### Shape

One potential application of a topology optimization model like the one I develop is to quickly get an idea of the rough shape of the structure, for example to evaluate available or required design space in the early stages of the design process, or to decide on suitable manufacturing methods for a given shape.

I will use this to define a minimum viable model. I want my model to predict shapes that overlap with the ground truth shapes at least to 90% on average.


### Volume

Furthermore, in practice, topology optimized mechanical components are often manufactured via casting (i.e. molten material is poured into a mold and allowed to solidify). One of the main cost drivers is actually the material volumen. For this reason, a good model should adhere to the specified material budget (i.e. volume fraction [0, 1]). I will therefore also report the volume fraction of the predicted structure, however I will not set strict requirements on it. It will be used a metric for reporting how well the model respects the material budget. Unreasonably large values will be investigated and the model adjusted accordingly.


### Material Density

Another thing to consider is that the result of our topology optimization is typically a binary material distribution. A 1 in a pixel indicates the presence of material, while a 0 its absence. A inherent property of the method we used to create the ground truth structures (so called SIMP method) is that it allows continuous values between 0 and 1. However, they have no physical meaning, since material is either present or absent in reality. The SIMP method handles this by penalizing intermediate values (Thats the P in SIMP, which stands for Penalization), this way we this approach tends to converge to almost binary values. We want our model to produce predictions that are also close to binary as well, however we cannot expect it to be more binary than the ground truth itself. Evaluate how much the predicted structure deviates from being strictly binary compared to the ground truth.

Similar to the volume fraction I will report this metric, however it will be a purely informative measure and not a strict requirement.

**Material Density in other metrics**

I will compute the compliance on the predicted structures rounded to binary values as well as with continuous densities. The continous density compliance will be the one that is used for comparison with the target compliance. The binary compliance will be reported as an additional metric to understand how well the predicted structure performs when strictly interpreted as a binary material distribution.

For the shape overlap, I will compute the intersection over union (IoU) between the predicted and target topologies after rounding them to binary values. This will give an indication of how well the predicted shape matches the ground truth shape, with a higher value indicating better overlap.

### Note on Error Metrics and Acceptable Values

Deriving acceptable error metrics for topology optimization results is very challenging. At the present form the topology optimization used in this project (2D, SIMP) serves at best as a rough idea of how a mechanical component should look like. The practicality of the result of the ground truth structures is therefore very limited. In practice topology optimized structure must fullfill a lot of requirements like:

- manufacturability (very hard to satisfy)
- CAD compatibility and digital representation 
- geometric constraints (e.g., minimum feature size, connectivity, symmetry)
- Maximum stresses
- safety factors

So topology optimization require a thorough post processing and/or more sophisticated methods to be practically useful. All of the above could also be considered for evaluating the predicted structures, depending on the intended application. Given the variety of requirements and constraints, there are just as many ways to evaluate the quality of a predicted structure.

Furthermore, the usefulness of the predicted structures varies widely depending on the actual application and priorities of the designer. For some applications a 5% compliance error might be acceptable, while for others even a 1% error could be critical. A 2% volumen fraction error can cause significant cost in terms of excessive material usage when a million components are being produced. It is however probably more than acceptable for a custom made 3D printed component.

I did therefore refrain from trying to derive acceptable error metrics for the predicted structures from practical considerations, since the ground truth structures themselves are hardly of any practical use in this form. They are more of a tool for studying and exploring. And even for this purpose each user must decide for themselves what constitutes an acceptable result. Hence, I based my evaluation primarily on the comparison with other deep learning models.


### Summary

| Metric | Description | Target Value |
|--------|-------------|-------|
| Compliance Error (Continuous) | Error in compliance for the predicted structure with continuous densities | Average <= 5%, Median <= 2% |
| Compliance Error (Binary) | Error in compliance for the predicted structure with binary densities |  |
| Shape Overlap | Overlap between the predicted and target topologies | Average >= 90% |
| Volume Error | Error in the volume of the predicted structure compared to the target structure |  |
| Density Error | Error indicating how far the predicted densities deviate from valid binary values (0 or 1) compared to the deviation of the target densities | |


## Results

I tested a lot of different model. I will present the whole process in the final report. Here, I will just present the key results for the best-performing model.

### Model

The best-performing model is quite a unspectacular Vision Transformer (ViT) as defined in src/models/VITV4.py. It has 1341568 parameters. I defined it with the following configurations:
- Embedding dimension: 128
- Attention layers: 6
- Patch size: 16
- Channels: 2 (This is so it can take the stress and the strain energy as a two-channel image input) 
- Overlap: 2 (Each patch overlaps with its neighbors by 1 on each side)


**Input**
- Fixed support positions on the boundary (represented as a binary mask)
- Unit load vector
- Load position
- Volume fraction (how much of the design domain should beoccupied by material)

Additionally, in preprocessing (not provided directly by users):
- 2-channel image representing the stress and strain energy for fully occupied space

The dataset I generated contains 30 000 samples with these input and output configurations. It is available at https://github.com/lucasvoncorvin/12435611_topology-optimization/releases/tag/dataset-v1


See the two visualizations below, the first one was taken from [1]. The second one is my own basic input visualization.

![Tabarraei et al. input](Assignment2_files/Model_input_tabarraei_et_al.png)
![Input visualization](Assignment2_files/input.png)

**Output**
- Predicted material distribution (density field)

![Output visualization](Assignment2_files/output.png)


**Training**

For training, I used a 80, 10, 10, split for the training, validation, and test sets respectively from the self generated dataset available at https://github.com/lucasvoncorvin/12435611_topology-optimization/releases/tag/dataset-v1. I trained it using the Adam optimizer with a learning rate of 0.001 and a ReduceLROnPlateau scheduler. The loss function was a equally weighted sum of 3 different loss functions: 
    - Mean Squared Error (Penalizes pixel-wise differences between the predicted and target densities)
    - Volume fraction error (defined in src/loss.py: VolumeFractionLoss, penalizes deviations of the predicted volume fraction from the target volume fraction)
    - Binary Mismatch error (defined in src/loss.py: BinaryMismatchLoss, this error measures how far the predicted densities deviate from valid binary values 0 or 1, compared to the deviation of the target densities)
The stress and strain energy input fields were further scaled using log1p(x) (= ln(1 + x)) before training and inference. This compresses large values, so that extreme values do not dominate the input range. Furthermore, a key aspect of training and also the single best improvement I came up with, was the normalization of the input image orientation. Since we only define one load at a time in the dataset and the load is probably the main defining factor for the optimal structure, I rotated and mirrored the input images to a normalized orientation. Namely, I set the load position to always be on the top boundary, on the left half of the image. This way I could avoid expensive data augmentation and improve training efficiency. For inference the input images is therefore first normalized in the same way before being fed into the model. The output is then transformed back to its original orientation.

The model was trained for 637 epochs, with dropout at various layers, with a dropout rate of 0.1. In the table below, you can see the key performance metrics of the best-performing model. I also include the target values in parentheses where applicable.


**Metrics**

| Metric | Mean | Median |
|--------|------|--------|
| Compliance Error (Continuous) | 0.73% (<5%) | 0.07% (<2%) |
| Compliance Error (Binary) | 0.73% | 0.06% |
| Shape Overlap | 96.18% | 97.52% (>90%)|
| Volume Error | 0.47% | 0.33% |
| Density Error | 0.21% | 0.20% |


We can see the that the model performs very well across all key metrics. It actually exceeds the expectations for our model by far and even outperforms the state of the art models found in the literature for the selected metrics, as noted in [Evaluation](#evaluation). It is so good, in fact, that I suspected I did something wrong and spent a considerable amount of time trying to find out where I might have made a mistake or overlooked something, however, I could not confirm any issues. Furthermore, my model has much fewer parameter (1 341 568 vs ~5M) then the most comparable model in [1]. A detailed discussion will follow in the final report.

Below you can see a few sample predictions made by the model.

**Good Predictions**

The vast majority of samples are predicted quite accurately.

![sample7_prediction.png](Assignment2_files/sample7_prediction.png)
![sample10_prediction.png](Assignment2_files/sample10_prediction.png)


**Floating Material**

A typical error of the model is due to its inability to take into account load paths. Since the model has no knowledge about the stress distribution in the output it often places material in locations that do not contribute to structural integrity, resulting in floating material that is not connected to the main load-bearing structure.

![sample11_prediction.png](Assignment2_files/sample11_prediction.png)


**Support Structures Placement**

Sometimes the optimal structure requires the placement of a dedicated support structure to another fixed boundary. Sometimes it does not. Whether a support structure is needed or not can change due to very subtle variations in the input. The model therefore struggles to consistently predict whether a support structure should be included or not. See the example below.

![sample32_prediction.png](Assignment2_files/sample32_prediction.png)

**Intricate Structures**

Another weakness of the model is its difficulty in accurately predicting intricate structures. An example can be seen below.

![sample49_prediction.png](Assignment2_files/sample49_prediction.png)


### Demo

I have prepared a jupyter notebook so you can try the model for yourself. It is very basic but it should give you an idea of what this whole thing actually is about.

## Breakdown of Time Spent

In general I spent way too much time just trying things out without formally tracking and evaluating it. I also could saved time by investigating existing tools and libraries instead of implementing everything from scratch.

Here is a rough breakdown of how I spent my time with respect to what I defined in Assignment 1. The times are rough estimates, since I did not keep a detailed log of my activities. The time stated is net time spent actively working on each task, not including e.g. waiting for training to complete (1 day ~ 10 hours):

| Task | Time Spent | Notes |
|------|----------|-----|
| Implement Vision Transformer model | 3 days | 1 day dataset generation + 1 for initial setup of model and data pipeline + 1 for debugging the initial implementation |
| Try to get initial results with basic ViT | 2 days | This took longer than expected due to debugging and badly implemented model. Also included setting up and trying out various cloud computing options, since I dont have cuda graphics card, which again took longer and was more complicated than anticipated |
| Explore architectural modifications | 2 days | Hereby I refer to modifications of the model as well as everything around it that needed to be adapted, e.g. datastructures and pipeline, automations. Especially wasserstein loss was cumbersome, and i ended up not even using it due to high computation cost and bad initial results. I also wasted a lot of time trying to get an initial badly designed data pipeline and data structure to work before reimplementing it much cleaner but almost from scratch. |
| Hyperparameter tuning | 2 days | Mostly I was waiting for trainings to complete, but the actual work was in analyzing the results and setting up evaluation helpers and scripts, changing the code to allow parametrize a lots of different things int the mode and the training configurations |
| Documentation and reporting of results | 1 day | Could have done it in half a day though, was just procrastinating a bit |

**Total Time Spent**: roughly 10 days ~ 100 hours 

## AI disclosure

I mostly avoided using AI. I do actually want to learn and solve problem myself. Still, I did use it in some parts which are clearly labeled. In these cases I always tried to implement it myself first and only asked AI for help. One exception to this is where I had to implement a Finite Element computation for data generation. Since, this is not easy and it would have taken quite some time to understand and implement it correctly, I used AI to assist me in this part. I consider this to be justified use of AI in this case, because the course primarily focuses on the development and evaluation of the machine learning model rather than the implementation of Finite Element computations. In addition this was in the dataset generation part, which was also not the main focus of my project, but only a necessary step, since I couldnt get a suitable dataset otherwise.
Further use of AI was limited to "tab to complete" suggestions and help with debugging / error analysis.

## Citations

- **[1]** Aaron Lutheran, Srijan Das and Alireza Tabarraei (May 2026). *[Physics-informed transformer for real-time high-fidelity topology optimization](https://doi.org/10.1007/s00158-026-04342-6)*.
