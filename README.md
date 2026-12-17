# 🍅 AI-Powered Tomato Disease Detection System

An AI-powered Tomato Disease Detection application developed using Python, Keras, Convolutional Neural Networks (CNN), and Streamlit to support early detection and classification of tomato leaf diseases.

The application allows users to upload images of tomato leaves and uses a trained deep learning model to predict the corresponding disease category.

The trained CNN model is serialized using Pickle and integrated into an interactive Streamlit application for real-time image classification and prediction.

This project demonstrates the practical application of artificial intelligence, deep learning, computer vision, and precision agriculture in solving agricultural challenges.

## 🚀 Features

- AI-powered tomato disease classification
- Convolutional Neural Network (CNN)
- Deep learning model development using Keras
- Tomato leaf image classification
- Image upload functionality
- Image preprocessing
- Real-time disease prediction
- Model serialization using Pickle
- Interactive Streamlit user interface
- Automated disease identification
- Support for early crop disease detection
- Data-driven agricultural decision-making

## 🎯 Project Objectives

- Develop a deep learning model for tomato disease classification.
- Automate tomato leaf disease identification using computer vision.
- Support early detection of agricultural diseases.
- Reduce dependence on manual disease identification.
- Develop an interactive and user-friendly prediction application.
- Demonstrate deep learning model integration into a web application.
- Support precision agriculture and intelligent crop management.
- Help farmers make informed crop management decisions.

## 🏗️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Keras | Deep learning model development |
| CNN | Image feature extraction and classification |
| Streamlit | Interactive web application |
| Pickle | Model serialization and loading |
| NumPy | Numerical operations and image array processing |
| Pillow | Image processing |
| Git | Version control |
| GitHub | Source code management |

## 🧠 Deep Learning Model

The application utilizes a Convolutional Neural Network (CNN) to identify and classify tomato leaf diseases based on visual characteristics.

CNNs are particularly effective for image classification because they automatically learn spatial features, patterns, textures, shapes, and other visual characteristics from images.

### CNN Architecture

A typical CNN architecture for tomato disease classification consists of:

- Input layer
- Convolutional layers
- ReLU activation functions
- Max pooling layers
- Flatten layer
- Fully connected dense layers
- Softmax output layer for multiclass classification

The convolutional layers extract relevant image features, while the classification layers determine the most likely disease category.

## 🍃 Tomato Disease Classification

Examples of tomato leaf disease categories commonly used in agricultural image classification datasets include:

| Disease | Description |
|---|---|
| Bacterial Spot | Bacterial infection causing dark spots on leaves |
| Early Blight | Fungal disease causing brown concentric leaf spots |
| Late Blight | Disease causing dark lesions and rapid plant deterioration |
| Leaf Mold | Fungal infection affecting tomato leaves |
| Septoria Leaf Spot | Fungal disease characterized by small circular spots |
| Spider Mites | Pest infestation causing leaf discoloration |
| Target Spot | Fungal infection producing circular leaf lesions |
| Tomato Mosaic Virus | Viral infection causing mottled leaf patterns |
| Yellow Leaf Curl Virus | Viral disease causing yellowing and leaf curling |
| Healthy | Tomato leaves without visible disease symptoms |

*The categories above are illustrative. The actual supported disease classes depend on the dataset used to train the model.*

## 📊 Model Development Workflow

### 1. Data Collection

A labeled dataset containing images of healthy and diseased tomato leaves is collected for model development.

### 2. Data Preprocessing

Images are prepared for deep learning model training through appropriate preprocessing techniques, such as:

- Image resizing
- Image normalization
- Image array conversion
- Class label encoding
- Training, validation, and testing dataset preparation

Data augmentation can also be applied to improve model generalization.

### 3. CNN Model Development

A Convolutional Neural Network is developed using Keras to extract image features and classify tomato leaf diseases.

### 4. Model Training

The CNN model learns relevant disease characteristics from labeled tomato leaf images.

### 5. Model Evaluation

The trained model can be evaluated using classification performance metrics, including:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Training and validation loss

### 6. Model Serialization

The trained model is serialized using Python's Pickle module for integration into the Streamlit application.

### 7. Application Integration

The serialized model is loaded into Streamlit, enabling users to upload tomato leaf images and receive disease predictions.

## 💾 Model Serialization Using Pickle

The trained CNN model is exported as a Pickle file, allowing it to be reused without retraining whenever the application is launched.

### Example Model Export

```python
import pickle

with open("tomato_model.pkl", "wb") as file:
    pickle.dump(model, file)
```

### Example Model Loading

```python
import pickle

with open("tomato_model.pkl", "rb") as file:
    model = pickle.load(file)
```

The loaded model is then used to generate predictions from preprocessed tomato leaf images.

**Note:** Pickle files should only be loaded from trusted sources. For improved Keras model compatibility and portability, the native `.keras` model format is recommended for future versions.

## 🖥️ Streamlit Application

Streamlit provides an interactive web interface that enables users to interact with the trained deep learning model without requiring programming knowledge.

The application workflow includes:

1. Upload a tomato leaf image.
2. Display the uploaded image.
3. Preprocess the image according to the model's input requirements.
4. Pass the processed image to the trained CNN model.
5. Generate a disease prediction.
6. Display the predicted disease category.

This provides an accessible interface for farmers, agricultural researchers, and other users interested in crop disease identification.

## 🏛️ System Architecture

```text
Tomato Leaf Image
        │
        ▼
Streamlit Web Application
        │
        ▼
Image Upload
        │
        ▼
Image Preprocessing
        │
        ▼
Serialized CNN Model (.pkl)
        │
        ▼
Feature Extraction
        │
        ▼
Disease Classification
        │
        ▼
Prediction Result
        │
        ▼
User Interface
```

## 📈 Model Performance Evaluation

The following metrics can be used to assess the performance of the CNN classification model.

| Metric | Description |
|---|---|
| Accuracy | Percentage of correctly classified images |
| Precision | Proportion of predicted positive cases that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion Matrix | Comparison of actual and predicted disease categories |
| Loss | Measures prediction error during model training |

Actual evaluation results should be obtained from the trained model's test dataset.

## 📁 Project Structure

Illustrative project structure:

```text
tomato_disease_detection/
│
├── app.py
├── tomato_model.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
├── notebooks/
│   └── model_training.ipynb
│
├── dataset/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   └── cnn_model.py
│
├── utils/
│   └── preprocessing.py
│
└── images/
    └── sample_leaf.jpg
```

## ⚙️ Installation and Configuration

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/tomato_disease_detection.git

cd tomato_disease_detection
```

### 2. Create a Virtual Environment

```bash
python -m venv env
```

Activate the environment on Windows:

```bash
env\Scripts\activate
```

On Linux/macOS:

```bash
source env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the main dependencies:

```bash
pip install tensorflow keras streamlit numpy pillow
```

Ensure the installed TensorFlow and Keras versions are compatible with the serialized model.

### 4. Configure the Trained Model

Ensure that the trained model file is available in the location specified by the Streamlit application.

```text
tomato_model.pkl
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

Access the application through:

```text
http://localhost:8501
```

## 🔄 Prediction Workflow

1. The user accesses the Streamlit application.
2. A tomato leaf image is uploaded.
3. The image is resized and converted into the required input format.
4. The image is normalized according to the training preprocessing procedure.
5. The serialized CNN model processes the image.
6. The model generates classification scores.
7. The predicted disease category is identified.
8. The prediction result is displayed on the Streamlit interface.

## 🌾 Agricultural Benefits

- Support for early crop disease detection
- Faster preliminary disease identification
- Improved crop health monitoring
- Reduced dependence on manual disease identification
- Support for minimizing agricultural losses
- Improved agricultural resource management
- Support for informed farming decisions
- Increased accessibility to AI-powered agricultural tools
- Foundation for precision agriculture
- Support for sustainable crop production

## 🏆 Project Achievements

- Developed an AI-powered tomato disease classification application.
- Implemented a Convolutional Neural Network using Keras.
- Applied computer vision techniques to agricultural disease classification.
- Serialized the trained deep learning model using Pickle.
- Integrated the trained model into an interactive Streamlit application.
- Implemented image upload and automated disease prediction functionality.
- Demonstrated end-to-end deep learning application development.
- Established a foundation for intelligent agricultural management systems.

## 🔮 Future Improvements

- Transfer learning using MobileNet, ResNet, or EfficientNet
- Migration to the native Keras model format
- Expanded tomato disease datasets
- Prediction confidence visualization
- Grad-CAM visualization for explainable AI
- Disease severity estimation
- Multiple crop disease classification
- Real-time camera-based disease detection
- Mobile application integration
- FastAPI integration for third-party applications
- Docker containerization
- AWS cloud deployment
- Integration with agricultural management systems

## 🌍 Potential Use Cases

- Commercial tomato farms
- Small-scale farmers
- Agricultural research institutions
- Agricultural extension services
- Greenhouse farming
- Precision agriculture platforms
- Agricultural technology companies
- Crop health monitoring systems

## 👨‍💻 Author

**AI/ML Engineer & Django Developer**

Specializing in Python, Machine Learning, Deep Learning, Computer Vision, Agentic AI, Django, FastAPI, intelligent automation, Docker, and AWS cloud deployment.

**GitHub:** https://github.com/ayoobas

## ⚠️ Disclaimer

The application provides AI-generated disease predictions based on the characteristics learned from its training dataset. Prediction accuracy may be affected by image quality, lighting conditions, disease severity, and environmental factors.

The application is intended to support agricultural decision-making and should not replace professional assessment by agricultural specialists.

## 📌 Conclusion

The AI-Powered Tomato Disease Detection System demonstrates how artificial intelligence, deep learning, and computer vision can address practical agricultural challenges.

By integrating Convolutional Neural Networks, Keras, Pickle, and Streamlit, the application provides an accessible platform for tomato disease classification while establishing a foundation for precision agriculture, intelligent crop monitoring, and sustainable agricultural development.
