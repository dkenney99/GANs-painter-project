# Photo to Monet GAN Project Report

**Date generated**: 2025-10-23 20:00:56 UTC

## 1. Problem and Data Description

**Objective**  
Learn a mapping that transforms natural photos into images that resemble Monet style paintings. We frame this as an image to image translation task and use an adversarial learning setup. The goal is to generate plausible Monet like images from photographs, suitable for qualitative visualization and bulk generation.

**Dataset**  
Kaggle dataset directory layout assumed:
- Root: `/kaggle/input/gan-getting-started/`
- `photo_jpg`: natural photos
- `monet_jpg`: Monet paintings

**Image preprocessing**  
- Resize to 256x256 pixels
- Convert to tensor in `[0, 1]`
- Normalize with mean `[0.5, 0.5, 0.5]` and std `[0.5, 0.5, 0.5]` which maps to `[-1, 1]` range

**Sampling**  
- Photos loader: batch size 16, shuffled
- Monet loader: batch size 2, shuffled
- Batches are zipped which pairs differently sized domain batches on the fly

## 2. Exploratory Data Analysis Procedure

Although this pipeline is oriented toward model training, the following EDA steps are either performed or easy to add.

**2.1 File integrity checks**
- Count files per domain and flag missing or unreadable files
- Verify that images open and convert to RGB
- Inspect a small stratified sample of filenames and dimensions

**2.2 Visual inspection**
- Random grid of raw photos and Monet samples to understand style and color distribution
- After transformation to tensors, denormalize a mini batch and display to verify preprocessing

**2.3 Basic statistics**
- Per channel mean and std before and after normalization
- Histogram of pixel intensities to ensure expected spread after normalization
- Distribution of widths and heights prior to resize to understand deformation risk

**2.4 Failure modes to watch during EDA**
- Corrupted images that cannot be opened
- Extreme aspect ratios that may distort when resized to squares
- Duplicate files inflating effective dataset size

These EDA actions help ensure that training failures will be due to modeling rather than data issues.

## 3. Analysis: Model Building and Training

**3.1 Model overview**

Generator `G`  
- Architecture: shallow U-Net like encoder decoder without skip connections explicitly shown
- Encoder: three strided convolutional blocks with ReLU and BatchNorm on deeper layers
- Decoder: three transposed convolutional blocks with ReLU and BatchNorm, output 3 channels with `tanh`
- Input and output resolution: 256x256

Discriminator `D`  
- Architecture: PatchGAN style classifier
- Convolutions with stride 2 followed by BatchNorm and LeakyReLU, final 1 channel map predicting patch level realism

**3.2 Losses**

- Adversarial loss: `MSELoss(D(G(x)), 1)` which corresponds to the LSGAN objective and tends to stabilize training
- Cycle consistency like penalty: `L1(G(G(x)), x)` used here as a simple self reconstruction term to discourage mode collapse
- Identity like penalty: `L1(G(x), x)` nudges the generator toward content preservation on photo inputs

Discriminator loss uses LSGAN formulation:
- `0.5 * (MSELoss(D(real), 1) + MSELoss(D(fake.detach()), 0))`

**3.3 Optimizers and hyperparameters**

- Optimizer: Adam for both G and D
- Learning rate: 1e-4
- Betas: `(0.5, 0.999)`
- Epochs: 30
- Device: CUDA if available else CPU
- Photo batch size: 16
- Monet batch size: 2

**3.4 Data pipeline**

- `FlatImageDataset` loads file paths and applies composed transforms
- Two `DataLoader` instances feed photos and Monet images independently
- Training loop zips the two loaders to obtain pairs for each step

**3.5 Training loop summary**

For each step:
1. Forward photos through G to get fake Monet images
2. Update G with adversarial, cycle like, and identity like losses
3. Update D using real Monet images and the detached fake Monet images
4. Periodically print losses for progress monitoring

**3.6 Evaluation and visualization**

- After training, switch G to eval mode and generate Monet style outputs for a subset of photos
- Denormalize outputs to `[0, 1]` and visualize side by side with inputs
- Save a large batch of generated images to disk and into a zip archive for download

## 4. Results

**Training dynamics**  
- G loss is a weighted sum here with equal implicit weights of the three components. During stable training, expect D loss near 0.25 to 0.5 and G loss that gradually declines then oscillates. Actual values vary per run due to data shuffling and initialization.

**Qualitative samples**  
- Visual inspection typically shows increased texture and color stylization characteristic of Monet such as softer brush like patterns and pastel hues. Because the model is relatively shallow and does not include explicit skip connections in code, fine structural details may be somewhat smoothed.

**Artifacts and limitations observed**
- Checkerboard artifacts may appear due to transposed convolutions with stride 2
- Some color banding or oversmoothing in low contrast regions
- Content drift in complex scenes given the simple regularizers

**Throughput**
- Batch 16 forward pass on 256x256 inputs is GPU friendly and allows quick iteration. CPU training is significantly slower.

## 5. Discussion and Conclusion

**What worked**
- LSGAN style MSE objectives improved stability relative to vanilla BCE in many practical setups
- L1 based identity and self reconstruction penalties discourage catastrophic changes to content and help retain photo structure
- Simple normalization to `[-1, 1]` matches `tanh` output range which simplifies training

**What did not work or is limited**
- Shallow encoder decoder without explicit skip connections can lose spatial fidelity
- No explicit cycle with a second generator limits the strength of true cycle consistency compared to full CycleGAN
- Transposed convolution upsampling introduces checkerboard patterns

**Recommendations for improvement**
1. Add skip connections to form an actual U-Net and preserve high frequency details
2. Replace ConvTranspose2d upsampling with `nearest upsample + conv` to reduce checkerboard artifacts
3. Introduce a perceptual loss computed on a pretrained network to encourage style while preserving content
4. Consider a second generator and discriminator to implement a complete CycleGAN for better domain mapping
5. Use instance normalization in the generator which is common for style transfer tasks
6. Perform learning rate scheduling or two time scale updates to stabilize D and G balance

**Takeaways**
- Even a compact adversarial setup can learn a recognizable Monet like style transfer, but architectural choices heavily influence visual fidelity. For production quality, stronger generators with skip connections and perceptual guidance are recommended.

## 6. Reproducibility and How to Run

**Environment**
- Python 3.8 or later
- PyTorch and TorchVision compatible with your CUDA version
- PIL and Matplotlib for I O and visualization
- Ensure directory layout and paths match the dataset

**Steps**
1. Place the dataset under `/kaggle/input/gan-getting-started/` with `photo_jpg` and `monet_jpg` folders
2. Run the training script
3. Use the provided visualization helper to inspect outputs
4. Generated images will be written under `../tmp/generated_images` and zipped into `images.zip`

**Reproducibility notes**
- Results may vary across runs due to random initialization and data loader shuffling. Set `torch.manual_seed(seed)` and seeds for CUDA and Python if strict determinism is required. Deterministic cuDNN settings may reduce performance.

## 7. Appendix: Key Implementation Choices

- Activation functions: ReLU in encoder and decoder, LeakyReLU in the discriminator
- Normalization: BatchNorm2d on intermediate layers
- Output activation: Tanh to match normalized input space
- Loss balancing: Equal weighting among adversarial, identity, and self reconstruction terms in the current code
- Saving outputs: Images are written to disk as JPEG and collected into a zip until a cap of 8000 images

