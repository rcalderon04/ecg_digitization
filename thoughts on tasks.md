Thoughts on tasks:
1. organize code into task-specific modules:
- lead segmentation, 
- fixing image deformations, 
- grid detection and removal, 
- normalizing colors and contrast, 
- physical unit recovery, 
- image-to–time-series conversion.

2. Use ECG-IMAGE-kit to generate images from ECG signals and digitze    
- https://github.com/alphanumericslab/ecg-image-kit/tree/main

3. Need to diagnose outlier of models on training set to give ideas about aspects and corner cases where model fails. I would like a tool to visually compare the digitized signal with the reference signal.

4. After converting the image into time series, post-processing can help. As we know, the time series must be resampled to a target sampling frequency to match the length of the expected time series. Unless you have better solutions, make sure to use customized linear-phase resampling filters with the same impulse response across all leads to avoid phase distortion. Nonlinear-phase filters may introduce post-extraction distortions that negatively impact your scores.
