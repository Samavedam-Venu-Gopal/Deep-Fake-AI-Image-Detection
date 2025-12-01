Deepfake AI Image Detection using ResNet-18

This project focuses on building a deep-learning model capable of detecting AI-generated (deepfake) images. Using a fine-tuned ResNet-18 architecture, the model classifies images as either Real or Fake. The project includes end-to-end components such as dataset preparation, augmentation, training, evaluation, inference, and visualization of performance metrics.

🚀 Features

End-to-end deepfake image classification system

ResNet-18 fine-tuned using transfer learning

Strong image preprocessing and augmentation pipeline

Model evaluation with:

Accuracy

Confusion Matrix

ROC Curve

Precision–Recall Curve

Histogram of predicted probabilities

Inference pipeline for predicting on new images

Modular and reusable code structure

📂 Project Structure
├── data/
│   ├── train/
│   ├── test/
│   └── validation/
├── models/
│   └── resnet18_deepfake.pth
├── notebooks/
│   └── DL_project_resnet_18_final.ipynb
├── scripts/
│   ├── train.py
│   ├── inference.py
│   └── utils.py
└── README.md

🧠 Model Architecture

Base model: ResNet-18 from PyTorch

Modified final fully connected layer to output 2 classes

Optimized using Adam optimizer

Loss function: CrossEntropyLoss

Trained over multiple epochs with scheduled learning rate adjustments

🛠️ Technologies Used

Python

PyTorch

NumPy

Pandas

Matplotlib

Scikit-Learn

Torchvision

📊 Evaluation Metrics

The notebook generates the following visualizations:

Training & validation accuracy curves

Confusion matrix

ROC curve (AUC score)

Precision–recall curve

Histogram of predicted scores

Prediction scatter plot

These help identify the model's strengths, weaknesses, and classification confidence.

🧪 Inference

You can run predictions on any new image using the inference script:

from inference import predict_image

result = predict_image("input.jpg", model_path="models/resnet18_deepfake.pth")
print("Prediction:", result)


Output:

Real  or  Fake

📥 Dataset

The project supports any custom dataset structured into train, test, and validation folders.

Each folder must contain two subfolders:

real/

fake/

▶️ How to Run
1. Install Dependencies
pip install torch torchvision matplotlib scikit-learn pandas numpy

2. Train the Model
python scripts/train.py

3. Run Inference
python scripts/inference.py --image image.jpg

📝 Results

The model achieves stable performance with strong separation between real and fake images.

It generalizes well to unseen samples thanks to augmentations and proper tuning.

📌 Future Improvements

Experiment with more advanced architectures (EfficientNet, Vision Transformers)

Add video deepfake detection

Build a web interface for real-time prediction

Add Grad-CAM explainability
