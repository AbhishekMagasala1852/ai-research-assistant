"""
Document Classifier using TensorFlow.
This is like teaching the assistant to organize books into categories!
"""
from typing import Dict  # Add this line at the top
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from loguru import logger
import os
import json

class DocumentClassifier:
    """
    This classifier learns to categorize documents.
    Like teaching a librarian to sort books by subject!
    """
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.classes = [
            "Artificial Intelligence",
            "Machine Learning",
            "Computer Vision",
            "Natural Language Processing",
            "Robotics",
            "Cyber Security",
            "Cloud Computing"
        ]
        self.model_path = "./data/models/classifier.h5"
        self.vectorizer_path = "./data/models/vectorizer.pkl"
        
    def create_sample_dataset(self):
        """
        Create a sample dataset for demonstration.
        """
        texts = []
        labels = []
        
        # Artificial Intelligence samples
        ai_texts = [
            "AI systems are designed to mimic human intelligence",
            "Machine learning is a subset of AI",
            "Neural networks are inspired by the human brain",
            "AI applications include speech recognition and language translation",
            "Artificial intelligence enables machines to learn from experience",
            "Deep learning is a branch of AI using neural networks"
        ]
        texts.extend(ai_texts)
        labels.extend([0] * len(ai_texts))
        
        # Machine Learning samples
        ml_texts = [
            "Supervised learning uses labeled data",
            "Decision trees are used for classification",
            "Regression models predict continuous values",
            "Clustering is an unsupervised learning technique",
            "Machine learning algorithms learn from data patterns",
            "Support vector machines are used for classification tasks"
        ]
        texts.extend(ml_texts)
        labels.extend([1] * len(ml_texts))
        
        # Computer Vision samples
        cv_texts = [
            "Computer vision processes images and videos",
            "Convolutional neural networks are used for image recognition",
            "Object detection identifies objects in images",
            "Face recognition is a computer vision application",
            "Image segmentation partitions images into regions",
            "Computer vision enables autonomous vehicles to see"
        ]
        texts.extend(cv_texts)
        labels.extend([2] * len(cv_texts))
        
        # Natural Language Processing samples
        nlp_texts = [
            "NLP deals with human language processing",
            "Text classification is a common NLP task",
            "Named entity recognition identifies entities in text",
            "Machine translation converts text between languages",
            "Sentiment analysis determines emotion in text",
            "Transformers are used for NLP tasks"
        ]
        texts.extend(nlp_texts)
        labels.extend([3] * len(nlp_texts))
        
        # Robotics samples
        robot_texts = [
            "Robotics involves designing and building robots",
            "Industrial robots automate manufacturing processes",
            "Robot kinematics deals with motion and positioning",
            "Autonomous robots navigate without human intervention"
        ]
        texts.extend(robot_texts)
        labels.extend([4] * len(robot_texts))
        
        # Cyber Security samples
        security_texts = [
            "Cyber security protects systems from attacks",
            "Encryption secures data in transit",
            "Network security prevents unauthorized access",
            "Malware detection identifies malicious software"
        ]
        texts.extend(security_texts)
        labels.extend([5] * len(security_texts))
        
        # Cloud Computing samples
        cloud_texts = [
            "Cloud computing provides on-demand services",
            "AWS offers cloud infrastructure and services",
            "Serverless computing runs code without managing servers",
            "Cloud storage enables data access from anywhere"
        ]
        texts.extend(cloud_texts)
        labels.extend([6] * len(cloud_texts))
        
        return texts, labels
    
    def preprocess_data(self, texts, labels):
        """
        Preprocess data for training.
        """
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(max_features=1000)
        X = self.vectorizer.fit_transform(texts).toarray()
        
        # Convert labels to one-hot encoding
        y = tf.keras.utils.to_categorical(labels, num_classes=len(self.classes))
        
        return X, y
    
    def build_model(self, input_shape):
        """
        Build the neural network model.
        """
        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(input_shape,)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(len(self.classes), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self):
        """
        Train the classifier.
        """
        logger.info("Starting model training...")
        
        # Get sample data
        texts, labels = self.create_sample_dataset()
        
        # Preprocess data
        X, y = self.preprocess_data(texts, labels)
        
        # Split into train and validation sets
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Build model
        self.model = self.build_model(X.shape[1])
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=30,
            batch_size=8,
            verbose=1
        )
        
        # Evaluate model
        test_loss, test_acc = self.model.evaluate(X_val, y_val, verbose=0)
        logger.info(f"Test accuracy: {test_acc:.4f}")
        
        # Save model and vectorizer
        self.save_model()
        
        return history
    
    def save_model(self):
        """Save the trained model"""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        self.model.save(self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)
        logger.info(f"Model saved to {self.model_path}")
    
    def load_model(self):
        """Load the trained model"""
        if os.path.exists(self.model_path):
            self.model = keras.models.load_model(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            logger.info("Model loaded successfully")
            return True
        return False
    
    def predict(self, text: str) -> Dict:
        """
        Predict document category.
        """
        if not self.model:
            if not self.load_model():
                return {"error": "Model not trained yet"}
        
        # Transform text to features
        X = self.vectorizer.transform([text]).toarray()
        
        # Predict
        predictions = self.model.predict(X)
        predicted_class = np.argmax(predictions)
        confidence = np.max(predictions)
        
        return {
            "category": self.classes[predicted_class],
            "confidence": float(confidence),
            "all_scores": {
                self.classes[i]: float(predictions[0][i])
                for i in range(len(self.classes))
            }
        }