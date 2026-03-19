# Handwritten Digit Classifier (MATLAB)

A neural network that classifies 27x27 handwritten digits (0–9) using gradient descent and backpropagation.

## Overview

This project is a neural network built from scratch in MATLAB to recognize handwritten digits. It takes 27x27 pixel images as input, processes them through a feedforward network, and predicts which digit (0–9) the image represents.

## Why I Built This

I built this project to get a better understanding of how neural networks actually work under the hood. Specifically, I wanted to see how forward propagation, backpropagation, and gradient descent all connect to train a model.

## Features

* Classifies 27x27 pixel handwritten digit images (0–9)
* Implements forward propagation
* Uses backpropagation to compute gradients
* Trains using gradient descent
* Outputs predicted digit labels

## Tech Stack

* MATLAB
* Neural Networks
* Gradient Descent
* Backpropagation

## How It Works

1. Each image is converted into a vector of pixel values
2. The data is passed through the network (forward propagation)
3. The predicted output is compared to the actual label
4. The error is calculated using a loss function
5. Backpropagation computes gradients for each weight
6. Weights are updated using gradient descent
7. The model improves over multiple training iterations

## How to Run

1. Open the project in MATLAB
2. Run the main script
3. The model will train and output predictions

## Results

The model is able to correctly classify handwritten digits after training.

**Accuracy:** ~96%

## Future Improvements

* Improve accuracy with more training data
* Visualize training loss over time
* Experiment with deeper or more complex architectures
* Implement Adam

