# CIFAR-10 Image Classification using a Feedforward Neural Network (FNN)

A beginner-friendly deep learning project that classifies images from the
CIFAR-10 dataset using a simple fully connected (Dense) neural network built
with Keras and TensorFlow.

## Overview

CIFAR-10 contains 60,000 color images (32×32 pixels, RGB) across 10 classes.
This notebook walks through the full workflow: loading the data, scaling and
flattening images, building and training an FNN, evaluating it on unseen data,
and visualizing errors with a confusion matrix.

| Label | Class      | Label | Class |
|-------|------------|-------|-------|
| 0     | airplane   | 5     | dog   |
| 1     | automobile | 6     | frog  |
| 2     | bird       | 7     | horse |
| 3     | cat        | 8     | ship  |
| 4     | deer       | 9     | truck |

## Dataset

- Source: `keras.datasets.cifar10` (downloaded automatically)
- Training set: 50,000 images, shape `(50000, 32, 32, 3)`
- Test set: 10,000 images, shape `(10000, 32, 32, 3)`
- Labels: integers 0–9, shape `(N, 1)`

## Workflow

1. **Load data** with `keras.datasets.cifar10.load_data()`
2. **Explore** the shapes and view a sample image (`x_train[0]` is a frog, class 6)
3. **Normalize** pixel values to the range 0–1 by dividing by 255
4. **Flatten** each image from `32×32×3` into a 3072-length vector, because Dense
   layers need 1D input. Labels (`y`) are left as they are, since they are already
   one number per image.
5. **Build the model**
6. **Train** for 20 epochs
7. **Evaluate** on the test set
8. **Predict** and convert softmax outputs to class labels with `np.argmax`
9. **Visualize** the results with a confusion matrix heatmap (Seaborn)

## Model Architecture

| Layer   | Units | Activation |
|---------|-------|------------|
| Input   | 3072  | -          |
| Dense   | 100   | ReLU       |
| Dense   | 60    | ReLU       |
| Dense   | 60    | ReLU       |
| Output  | 10    | Softmax    |

- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Metric:** Accuracy
- **Epochs:** 20

## Results

| Set      | Accuracy | Loss  |
|----------|----------|-------|
| Training | ~51%     | ~1.36 |
| Test     | ~49%     | ~1.44 |

A plain FNN treats every pixel independently and ignores spatial structure,
so accuracy is limited. This notebook is a baseline and a good starting point
for understanding the basics.

## Requirements

- Python 3.8+
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

```bash
pip install tensorflow numpy matplotlib seaborn notebook
```

## How to Run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
jupyter notebook CIFAR10_dataset_FNN.ipynb
```

Run all cells in order. The dataset downloads automatically on first run.

## Possible Improvements

- Use a **Convolutional Neural Network (CNN)**, which typically reaches 70–80%+
  on CIFAR-10
- Add Dropout or Batch Normalization to reduce overfitting
- Use data augmentation
- Tune hyperparameters (layer sizes, learning rate, epochs)
- Add a validation split and plot training curves

## Key Takeaways

- Why pixel values are scaled to 0–1
- Why input images must be flattened for Dense layers, but labels do not
- How softmax outputs map to class predictions
- How to read a confusion matrix to see which classes get confused

