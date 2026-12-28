# Handwritten Digit Recognizer

Classical machine learning on the scikit-learn digits dataset (1,797 images of 8x8 pixels, values 0-16), plus a small Flask web app where you draw a digit and get a prediction.

## What it does

1. Splits the data into train (75%) and test (25%), stratified by digit.
2. Compares k-NN, logistic regression, random forest and an RBF SVM with 5-fold cross-validation on the training split.
3. Tunes the best model (SVM) with a grid search on the training split.
4. Evaluates once on the 450 held-out images and saves a confusion matrix and a figure of the mistakes.
5. Serves the model through a Flask app with a drawing canvas and a JSON endpoint.

## Results (seed 42)

| Model | 5-fold CV accuracy |
|---|---|
| SVM (RBF) | 0.979 +/- 0.005 |
| Random forest | 0.977 +/- 0.011 |
| k-NN (k=3) | 0.973 +/- 0.004 |
| Logistic regression | 0.966 +/- 0.010 |

Tuned SVM (C=5, gamma=0.01): **test accuracy 0.982 (8 errors out of 450)**. Numbers are in [`results/metrics.json`](results/metrics.json).

![confusion matrix](results/confusion_matrix.png)
![mistakes](results/misclassified.png)

The mistakes are mostly thin or ambiguous strokes (8 versus 1, 9 versus 7), which are hard to tell apart even by eye at 8x8 resolution.

## Run it

```bash
pip install -r requirements.txt
python train.py          # trains, writes results/ and model.joblib
python app.py            # open http://127.0.0.1:5000 and draw a digit
python -m pytest -q      # tests (API and input validation)
```

API: `POST /predict` with `{"pixels": [64 numbers between 0 and 16]}` returns `{"digit": 7, "scores": [...]}`. Bad input returns HTTP 400.

## Limitations

- The 98% figure is for the dataset's own 8x8 images. Digits drawn with a mouse look different (stroke width, centring, anti-aliasing), so accuracy on the canvas will be lower. The canvas page is served and its JSON API is tested, but I have not measured accuracy on drawn digits.
- With only 450 test images, one extra error moves accuracy by about 0.2 points.
- A convolutional network on a larger dataset such as MNIST would be the natural next step.

## Author

Dhanush Padayana Jayant
