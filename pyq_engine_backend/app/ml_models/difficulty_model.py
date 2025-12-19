"""
Difficulty classification model using machine learning
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import joblib
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from app.core.config import settings
from app.core.logger import logger
from app.utils.text_utils import TextPreprocessor

class DifficultyModel:
    """
    Machine learning model for difficulty classification
    """
    
    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        self.text_preprocessor = TextPreprocessor()
        self.vectorizer = None
        self.model = None
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        self.is_trained = False
        
        # Feature importance tracking
        self.feature_importance = {}
        
    def extract_features(self, text: str, marks: Optional[int] = None) -> Dict[str, float]:
        """
        Extract features from question text for difficulty classification
        
        Args:
            text: Question text
            marks: Question marks (optional)
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # Text-based features
        clean_text = self.text_preprocessor.clean_text(text)
        words = clean_text.split()
        sentences = self.text_preprocessor.split_sentences(text)
        
        # Basic text features
        features['word_count'] = len(words)
        features['sentence_count'] = len(sentences)
        features['avg_sentence_length'] = len(words) / len(sentences) if sentences else 0
        features['avg_word_length'] = sum(len(word) for word in words) / len(words) if words else 0
        
        # Vocabulary complexity
        unique_words = set(words)
        features['unique_word_ratio'] = len(unique_words) / len(words) if words else 0
        features['lexical_diversity'] = len(unique_words)
        
        # Readability scores (simplified)
        if features['avg_sentence_length'] > 0 and features['avg_word_length'] > 0:
            # Flesch Reading Ease approximation
            flesch = 206.835 - (1.015 * features['avg_sentence_length']) - (84.6 * features['avg_word_length'])
            features['flesch_score'] = max(0, min(100, flesch))
            
            # Automated Readability Index approximation
            ari = 4.71 * features['avg_word_length'] + 0.5 * features['avg_sentence_length'] - 21.43
            features['ari_score'] = max(1, ari)
        
        # Question type indicators
        text_lower = text.lower()
        
        # Easy question indicators
        easy_keywords = ['define', 'state', 'list', 'name', 'what is', 'what are',
                        'identify', 'mention', 'write', 'give', 'simple', 'basic']
        features['easy_keyword_count'] = sum(1 for kw in easy_keywords if kw in text_lower)
        
        # Medium question indicators
        medium_keywords = ['explain', 'describe', 'discuss', 'compare', 'contrast',
                          'illustrate', 'interpret', 'summarize', 'analyze', 'evaluate']
        features['medium_keyword_count'] = sum(1 for kw in medium_keywords if kw in text_lower)
        
        # Hard question indicators
        hard_keywords = ['design', 'develop', 'create', 'construct', 'formulate',
                        'synthesize', 'justify', 'critique', 'investigate', 'research',
                        'prove', 'derive', 'theorem', 'lemma', 'corollary']
        features['hard_keyword_count'] = sum(1 for kw in hard_keywords if kw in text_lower)
        
        # Structural features
        features['has_diagram'] = int('diagram' in text_lower or 'figure' in text_lower)
        features['has_table'] = int('table' in text_lower)
        features['has_code'] = int('code' in text_lower or 'algorithm' in text_lower or 'program' in text_lower)
        features['has_math'] = int('equation' in text_lower or 'formula' in text_lower or 
                                  'calculate' in text_lower or 'derive' in text_lower)
        
        # Question length features
        features['question_length'] = len(text)
        features['question_complexity'] = features['hard_keyword_count'] - features['easy_keyword_count']
        
        # Marks feature
        if marks is not None:
            features['marks'] = marks
            # Marks complexity ratio
            features['marks_complexity'] = marks / 10  # Normalize to 0-1 scale
        
        return features
    
    def prepare_training_data(self, questions: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare training data from question dictionaries
        
        Args:
            questions: List of question dictionaries with 'text', 'difficulty', and optional 'marks'
            
        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        features_list = []
        labels = []
        
        for question in questions:
            text = question.get('text', '') or question.get('clean_text', '')
            difficulty = question.get('difficulty')
            marks = question.get('marks')
            
            if text and difficulty:
                # Extract features
                features = self.extract_features(text, marks)
                features_list.append(features)
                labels.append(difficulty)
        
        # Convert to DataFrame
        df = pd.DataFrame(features_list)
        labels_series = pd.Series(labels)
        
        # Handle missing values
        df = df.fillna(0)
        
        return df, labels_series
    
    def train(self, training_data: List[Dict[str, Any]], 
              test_size: float = 0.2, 
              random_state: int = 42) -> Dict[str, Any]:
        """
        Train the difficulty classification model
        
        Args:
            training_data: List of training examples
            test_size: Proportion for test split
            random_state: Random seed
            
        Returns:
            Dictionary with training results
        """
        # Prepare data
        X, y = self.prepare_training_data(training_data)
        
        if len(X) < 50:  # Minimum samples needed
            logger.warning(f"Insufficient training data: {len(X)} samples")
            return {"error": "Insufficient training data"}
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        # Handle class imbalance with SMOTE
        smote = SMOTE(random_state=random_state)
        
        # Select model based on type
        if self.model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
                class_weight='balanced',
                n_jobs=-1
            )
        elif self.model_type == "xgboost":
            model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=random_state,
                use_label_encoder=False,
                eval_metric='mlogloss'
            )
        elif self.model_type == "lightgbm":
            model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=random_state,
                class_weight='balanced'
            )
        elif self.model_type == "svm":
            model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                random_state=random_state,
                class_weight='balanced',
                probability=True
            )
        elif self.model_type == "neural_network":
            model = MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=random_state
            )
        else:  # Default to Random Forest
            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=random_state,
                class_weight='balanced'
            )
        
        # Create pipeline with SMOTE
        pipeline = ImbPipeline([
            ('smote', smote),
            ('classifier', model)
        ])
        
        # Train model
        logger.info(f"Training {self.model_type} model on {len(X_train)} samples...")
        pipeline.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred = pipeline.predict(X_test)
        y_pred_proba = pipeline.predict_proba(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Get classification report
        report = classification_report(
            y_test, 
            y_pred, 
            target_names=self.label_encoder.classes_,
            output_dict=True
        )
        
        # Store model and vectorizer
        self.model = pipeline
        self.is_trained = True
        
        # Extract feature importance if available
        if hasattr(model, 'feature_importances_'):
            importance_dict = dict(zip(X.columns, model.feature_importances_))
            self.feature_importance = dict(sorted(
                importance_dict.items(),
                key=lambda x: x[1],
                reverse=True
            ))
        
        # Cross-validation scores
        cv_scores = cross_val_score(pipeline, X, y_encoded, cv=5, scoring='accuracy')
        
        results = {
            "model_type": self.model_type,
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "accuracy": accuracy,
            "f1_score": f1,
            "cv_mean_accuracy": cv_scores.mean(),
            "cv_std_accuracy": cv_scores.std(),
            "classification_report": report,
            "feature_importance": self.feature_importance,
            "classes": self.label_encoder.classes_.tolist()
        }
        
        logger.info(f"Model trained with accuracy: {accuracy:.3f}")
        return results
    
    def predict(self, text: str, marks: Optional[int] = None) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict difficulty of a question
        
        Args:
            text: Question text
            marks: Question marks (optional)
            
        Returns:
            Tuple of (predicted_difficulty, confidence, probability_dict)
        """
        if not self.is_trained or self.model is None:
            # Fallback to rule-based prediction
            return self._rule_based_prediction(text, marks)
        
        try:
            # Extract features
            features = self.extract_features(text, marks)
            
            # Convert to DataFrame
            features_df = pd.DataFrame([features])
            features_df = features_df.fillna(0)
            
            # Ensure all training features are present
            for col in self.model.named_steps['classifier'].feature_names_in_:
                if col not in features_df.columns:
                    features_df[col] = 0
            
            # Reorder columns to match training
            features_df = features_df[self.model.named_steps['classifier'].feature_names_in_]
            
            # Predict
            prediction_encoded = self.model.predict(features_df)[0]
            probabilities = self.model.predict_proba(features_df)[0]
            
            # Decode prediction
            predicted_class = self.label_encoder.inverse_transform([prediction_encoded])[0]
            
            # Create probability dictionary
            prob_dict = {
                self.label_encoder.classes_[i]: float(prob)
                for i, prob in enumerate(probabilities)
            }
            
            confidence = max(probabilities)
            
            return predicted_class, confidence, prob_dict
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            # Fallback to rule-based
            return self._rule_based_prediction(text, marks)
    
    def _rule_based_prediction(self, text: str, marks: Optional[int] = None) -> Tuple[str, float, Dict[str, float]]:
        """Rule-based fallback prediction"""
        features = self.extract_features(text, marks)
        
        # Calculate scores for each difficulty
        easy_score = features.get('easy_keyword_count', 0)
        medium_score = features.get('medium_keyword_count', 0)
        hard_score = features.get('hard_keyword_count', 0)
        
        # Adjust based on marks
        if marks is not None:
            if marks <= 3:
                easy_score += 2
            elif marks <= 7:
                medium_score += 2
            else:
                hard_score += 2
        
        # Adjust based on length
        word_count = features.get('word_count', 0)
        if word_count < 50:
            easy_score += 1
        elif word_count < 150:
            medium_score += 1
        else:
            hard_score += 1
        
        # Determine difficulty
        scores = {
            'easy': easy_score,
            'medium': medium_score,
            'hard': hard_score
        }
        
        predicted = max(scores, key=scores.get)
        total = sum(scores.values())
        confidence = scores[predicted] / total if total > 0 else 0.5
        
        # Normalize probabilities
        prob_dict = {
            'easy': easy_score / total if total > 0 else 0.33,
            'medium': medium_score / total if total > 0 else 0.33,
            'hard': hard_score / total if total > 0 else 0.33
        }
        
        return predicted, confidence, prob_dict
    
    def save_model(self, output_dir: Path):
        """Save trained model to disk"""
        if not self.is_trained or self.model is None:
            logger.warning("No trained model to save")
            return
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = output_dir / f"difficulty_model_{self.model_type}.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'label_encoder': self.label_encoder,
                'model_type': self.model_type,
                'feature_importance': self.feature_importance
            }, f)
        
        # Save feature information
        features_path = output_dir / "difficulty_features.json"
        import json
        with open(features_path, 'w', encoding='utf-8') as f:
            json.dump({
                'feature_importance': self.feature_importance,
                'model_type': self.model_type,
                'is_trained': self.is_trained
            }, f, indent=2)
        
        logger.info(f"Difficulty model saved to {model_path}")
    
    def load_model(self, model_path: Path):
        """Load trained model from disk"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.label_encoder = model_data['label_encoder']
            self.model_type = model_data.get('model_type', 'random_forest')
            self.feature_importance = model_data.get('feature_importance', {})
            self.is_trained = True
            
            logger.info(f"Difficulty model loaded from {model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load difficulty model: {e}")
    
    def optimize_hyperparameters(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Optimize model hyperparameters using grid search
        
        Args:
            X: Feature matrix
            y: Labels
            
        Returns:
            Dictionary with optimization results
        """
        if len(X) < 100:
            logger.warning("Insufficient data for hyperparameter optimization")
            return {"error": "Insufficient data"}
        
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Define parameter grid based on model type
        if self.model_type == "random_forest":
            param_grid = {
                'classifier__n_estimators': [100, 200, 300],
                'classifier__max_depth': [10, 15, 20, None],
                'classifier__min_samples_split': [2, 5, 10],
                'classifier__min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=42, class_weight='balanced')
        elif self.model_type == "xgboost":
            param_grid = {
                'classifier__n_estimators': [100, 200, 300],
                'classifier__max_depth': [6, 8, 10],
                'classifier__learning_rate': [0.01, 0.1, 0.2],
                'classifier__subsample': [0.8, 0.9, 1.0]
            }
            base_model = xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')
        else:
            logger.warning(f"Hyperparameter optimization not implemented for {self.model_type}")
            return {"error": f"Optimization not implemented for {self.model_type}"}
        
        # Create pipeline with SMOTE
        smote = SMOTE(random_state=42)
        pipeline = ImbPipeline([
            ('smote', smote),
            ('classifier', base_model)
        ])
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            pipeline,
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        logger.info(f"Starting hyperparameter optimization for {self.model_type}...")
        grid_search.fit(X, y_encoded)
        
        # Store best model
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        results = {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_,
            "best_estimator": str(grid_search.best_estimator_),
            "cv_results": {
                "mean_test_score": grid_search.cv_results_['mean_test_score'].tolist(),
                "std_test_score": grid_search.cv_results_['std_test_score'].tolist(),
                "params": grid_search.cv_results_['params']
            }
        }
        
        logger.info(f"Hyperparameter optimization complete. Best score: {grid_search.best_score_:.3f}")
        return results
    
    def analyze_feature_importance(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Analyze feature importance for difficulty classification
        
        Args:
            X: Feature matrix
            y: Labels
            
        Returns:
            DataFrame with feature importance
        """
        if self.model is None or not self.is_trained:
            # Train a simple model for analysis
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X, self.label_encoder.fit_transform(y))
        else:
            model = self.model.named_steps['classifier']
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_names = X.columns
            
            # Create DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            self.feature_importance = dict(zip(importance_df['feature'], importance_df['importance']))
            
            return importance_df
        else:
            logger.warning("Model does not support feature importance analysis")
            return pd.DataFrame()
    
    def batch_predict(self, questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Predict difficulty for multiple questions
        
        Args:
            questions: List of question dictionaries
            
        Returns:
            List of questions with predicted difficulty
        """
        results = []
        
        for question in questions:
            text = question.get('text', '') or question.get('clean_text', '')
            marks = question.get('marks')
            
            if text:
                difficulty, confidence, probabilities = self.predict(text, marks)
                
                # Add prediction to question
                result = {
                    **question,
                    'predicted_difficulty': difficulty,
                    'difficulty_confidence': confidence,
                    'difficulty_probabilities': probabilities,
                    'difficulty_features': self.extract_features(text, marks)
                }
                
                results.append(result)
        
        return results