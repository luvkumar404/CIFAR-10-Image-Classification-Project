# CIFAR-10 Image Classification Project

This project is a deep learning model for image classification on the CIFAR-10 dataset. It includes a training script, a Flask API to serve the model, and a Streamlit web application for interactive predictions.

## Project Structure

- `flask_app.py`: A Flask application to serve the trained model as a REST API.
- `streamlit_app.py`: A Streamlit web application for users to upload images and get predictions.
- `model.py`: Defines the neural network architecture for the classification model.
- `train.py`: The script to train the model on the CIFAR-10 dataset.
- `predict_client.py`: A client script to test the Flask API.
- `utils.py`: Utility functions used across the project.
- `data/`: Directory to store the CIFAR-10 dataset.
- `saved_models/`: Directory to store the trained model checkpoints.

## Getting Started

### Prerequisites

- Python 3.x
- PyTorch
- Flask
- Streamlit
- Other dependencies (add as needed)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/luvkumar404/CIFAR-10-Image-Classification-Project.git
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. **Train the model:**
   ```bash
   python train.py
   ```
2. **Run the Flask API:**
   ```bash
   python flask_app.py
   ```
3. **Run the Streamlit web app:**
   ```bash
   streamlit run streamlit_app.py
   ```
