"""
Classification Models
Train and use models for priority, department, and type classification.
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"


class TicketClassifier:
    """Multi-task classifier for support tickets."""
    
    def __init__(self):
        self.models = {}
        self.vectorizer = None
        self.label_encoders = {}
        
    def load_data(self):
        """Load processed training data."""
        print("📂 Loading training data...")
        
        train = pd.read_csv(PROCESSED_DIR / "train.csv")
        val = pd.read_csv(PROCESSED_DIR / "val.csv")
        test = pd.read_csv(PROCESSED_DIR / "test.csv")
        
        with open(PROCESSED_DIR / "label_encoders.json", 'r') as f:
            self.label_encoders = json.load(f)
        
        print(f"   Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
        
        return train, val, test
    
    def train_vectorizer(self, texts):
        """Train TF-IDF vectorizer."""
        print("\n🔤 Training TF-IDF vectorizer...")
        
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        
        X = self.vectorizer.fit_transform(texts)
        print(f"   Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        print(f"   Feature matrix shape: {X.shape}")
        
        return X
    
    def train_classifier(self, X_train, y_train, X_val, y_val, task_name):
        """Train a classifier for a specific task."""
        print(f"\n🧠 Training {task_name} classifier...")
        
        # Try multiple classifiers and pick the best
        classifiers = [
            ('LogisticRegression', LogisticRegression(max_iter=1000, class_weight='balanced')),
            ('RandomForest', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)),
            ('LinearSVC', LinearSVC(class_weight='balanced', max_iter=2000)),
        ]
        
        best_model = None
        best_accuracy = 0
        best_name = ""
        
        for name, clf in classifiers:
            try:
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_val)
                accuracy = accuracy_score(y_val, y_pred)
                print(f"   {name}: {accuracy:.4f}")
                
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_model = clf
                    best_name = name
            except Exception as e:
                print(f"   {name}: Failed - {e}")
        
        print(f"   ✅ Best model: {best_name} ({best_accuracy:.4f})")
        
        return best_model, best_accuracy
    
    def evaluate(self, X_test, y_test, model, task_name):
        """Evaluate a trained model."""
        print(f"\n📊 Evaluating {task_name} classifier...")
        
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        print(f"   Accuracy: {accuracy:.4f}")
        
        # Get class names
        if task_name in self.label_encoders:
            class_names = self.label_encoders[task_name]['classes']
        else:
            class_names = None
        
        print("\n   Classification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
        
        # Calculate AUC if probability available
        auc_score = "N/A"
        if hasattr(model, "predict_proba"):
            try:
                from sklearn.metrics import roc_auc_score
                y_prob = model.predict_proba(X_test)
                # For multi-class, need ova/ovr
                if len(np.unique(y_test)) > 2:
                    auc_score = roc_auc_score(y_test, y_prob, multi_class='ovr')
                else:
                    auc_score = roc_auc_score(y_test, y_prob[:, 1])
                print(f"   AUC-ROC Score: {auc_score:.4f}")
            except Exception as e:
                print(f"   Could not calculate AUC: {e}")

        return {
            'accuracy': accuracy,
            'auc': auc_score,
            'predictions': y_pred.tolist(),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
    
    def train_all(self):
        """Train all classifiers."""
        print("🎫 Training Support Ticket Classifiers")
        print("=" * 50)
        
        # Load data
        train, val, test = self.load_data()
        
        # Train vectorizer on all training text
        X_train = self.train_vectorizer(train['text'].fillna(''))
        X_val = self.vectorizer.transform(val['text'].fillna(''))
        X_test = self.vectorizer.transform(test['text'].fillna(''))
        
        results = {}
        tasks = ['priority', 'queue', 'type']
        
        for task in tasks:
            encoded_col = f'{task}_encoded'
            
            if encoded_col not in train.columns:
                print(f"\n⚠️  Skipping {task} - no encoded labels found")
                continue
            
            y_train = train[encoded_col]
            y_val = val[encoded_col]
            y_test = test[encoded_col]
            
            # Train
            model, val_accuracy = self.train_classifier(X_train, y_train, X_val, y_val, task)
            
            # Evaluate on test set
            eval_results = self.evaluate(X_test, y_test, model, task)
            
            self.models[task] = model
            results[task] = {
                'val_accuracy': val_accuracy,
                'test_accuracy': eval_results['accuracy']
            }
        
        return results
    
    def save_models(self):
        """Save trained models and vectorizer."""
        print("\n💾 Saving models...")
        
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        
        # Save vectorizer
        joblib.dump(self.vectorizer, MODELS_DIR / "vectorizer.joblib")
        
        # Save each classifier
        for task, model in self.models.items():
            joblib.dump(model, MODELS_DIR / f"{task}_classifier.joblib")
        
        # Save model info
        model_info = {
            'tasks': list(self.models.keys()),
            'vectorizer_vocab_size': len(self.vectorizer.vocabulary_) if self.vectorizer else 0,
            'label_encoders': self.label_encoders
        }
        
        with open(MODELS_DIR / "model_info.json", 'w') as f:
            json.dump(model_info, f, indent=2)
        
        print(f"   Saved to {MODELS_DIR}")
    
    def load_models(self):
        """Load trained models."""
        print("📂 Loading models...")
        
        self.vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
        
        with open(MODELS_DIR / "model_info.json", 'r') as f:
            model_info = json.load(f)
        
        self.label_encoders = model_info['label_encoders']
        
        for task in model_info['tasks']:
            self.models[task] = joblib.load(MODELS_DIR / f"{task}_classifier.joblib")
        
        print(f"   Loaded {len(self.models)} classifiers")
    
    def predict(self, text):
        """Predict all labels for a new ticket."""
        if not self.vectorizer or not self.models:
            self.load_models()
        
        # Vectorize input
        X = self.vectorizer.transform([text])
        
        predictions = {}
        
        for task, model in self.models.items():
            pred_encoded = model.predict(X)[0]
            
            # Get probabilities if available
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X)[0]
                confidence = float(max(proba))
            else:
                confidence = 0.8  # Default for SVM
            
            # Decode label
            if task in self.label_encoders:
                classes = self.label_encoders[task]['classes']
                pred_label = classes[pred_encoded] if pred_encoded < len(classes) else 'Unknown'
            else:
                pred_label = str(pred_encoded)
            
            predictions[task] = {
                'label': pred_label,
                'confidence': round(confidence, 3)
            }
        
        return predictions


def main():
    parser = argparse.ArgumentParser(description='Ticket Classifier Training')
    parser.add_argument('--train', action='store_true', help='Train new models')
    parser.add_argument('--predict', type=str, help='Predict labels for input text')
    args = parser.parse_args()
    
    classifier = TicketClassifier()
    
    if args.train:
        results = classifier.train_all()
        classifier.save_models()
        
        print("\n" + "=" * 50)
        print("✨ Training complete!")
        print("\nResults Summary:")
        for task, metrics in results.items():
            print(f"   {task}: Val={metrics['val_accuracy']:.3f}, Test={metrics['test_accuracy']:.3f}")
    
    elif args.predict:
        predictions = classifier.predict(args.predict)
        print("\n🎫 Predictions:")
        for task, pred in predictions.items():
            print(f"   {task}: {pred['label']} (confidence: {pred['confidence']})")
    
    else:
        # Demo prediction
        demo_texts = [
            "I cannot login to my account. The password reset isn't working!",
            "I want to upgrade my subscription to premium plan",
            "The application keeps crashing on startup. This is urgent!",
        ]
        
        print("🎫 Demo Predictions")
        print("=" * 50)
        
        for text in demo_texts:
            print(f"\n📝 Text: {text[:60]}...")
            predictions = classifier.predict(text)
            for task, pred in predictions.items():
                print(f"   {task}: {pred['label']} ({pred['confidence']:.0%})")


if __name__ == "__main__":
    main()
