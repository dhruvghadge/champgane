# Champgane — Deep Learning Image Classifier

A compact PyTorch project that teaches a convolutional neural network (CNN) to distinguish two generated image patterns:

- **Circle**: a filled circle at a random position
- **Square**: a filled square at a random position

It is deliberately self-contained: no dataset download is needed. Running the training script creates the data, trains the model, prints evaluation metrics, and writes a visual prediction grid to `outputs/predictions.png`.

## Run

```bash
pip install -r requirements.txt
python train.py
```

## Output

The script saves:

- `outputs/predictions.png` — test examples with predicted / actual labels
- `outputs/training_metrics.png` — loss and accuracy curves

## Model

The CNN uses two convolution blocks followed by adaptive average pooling and a linear classification head. It trains for 12 epochs on 1,000 generated 32×32 grayscale images and evaluates against 240 held-out images.
