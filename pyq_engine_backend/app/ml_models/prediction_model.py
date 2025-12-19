"""
Prediction model for forecasting question occurrence
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import joblib
import pickle
from datetime import datetime, timedelta
from collections import defaultdict, Counter
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from app.core.config import settings
from app.core.logger import logger
# from app.classification.difficulty_model import DifficultyModel
# from app.classification.keyword_mapper import KeywordMapper

class PredictionModel:
    """
    Advanced prediction model for question occurrence forecasting
    """
    
    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        # self.difficulty_model = DifficultyModel()
        # self.keyword_mapper = KeywordMapper()
        self.scaler = StandardScaler()
        self.models = {}  # Multiple models for different prediction horizons
        self.is_trained = False
        self.feature_columns = []
        
        # Prediction horizons (in years)
        self.horizons = [1, 2, 3]  # Predict for next 1, 2, 3 years
        
    def extract_features(self, question: Dict[str, Any], current_year: int) -> Dict[str, float]:
        """
        Extract predictive features from question data
        
        Args:
            question: Question dictionary
            current_year: Current year for recency calculation
            
        Returns:
            Dictionary of features
        """
        features = {}
        
        # Historical features
        year = question.get('year', current_year - 1)
        features['years_since_appearance'] = current_year - year
        features['recency'] = 1.0 / (1 + features['years_since_appearance'])
        
        # Frequency features
        frequency = question.get('frequency', 1)
        features['frequency'] = frequency
        features['frequency_normalized'] = min(frequency / 10, 1.0)  # Cap at 10
        
        # Marks features
        marks = question.get('marks', 0)
        features['marks'] = marks
        features['marks_normalized'] = marks / 20  # Assuming max 20 marks
        
        # Difficulty features
        difficulty = question.get('difficulty', 'medium')
        difficulty_scores = {'easy': 0.3, 'medium': 0.5, 'hard': 0.7}
        features['difficulty_score'] = difficulty_scores.get(difficulty, 0.5)
        
        # Topic features (if available)
        topic = question.get('topic', '')
        features['has_topic'] = 1.0 if topic else 0.0
        
        # Text features
        text = question.get('text', '') or question.get('clean_text', '')
        text_length = len(text) if text else 0
        features['text_length'] = text_length
        features['text_length_normalized'] = min(text_length / 1000, 1.0)
        
        # Seasonal features (exam patterns)
        exam_type = question.get('exam_type', '')
        features['is_endsem'] = 1.0 if 'end' in str(exam_type).lower() else 0.0
        features['is_midsem'] = 1.0 if 'mid' in str(exam_type).lower() else 0.0
        
        # Subject features
        subject = question.get('subject', '')
        features['subject_complexity'] = self._get_subject_complexity(subject)
        
        # Year pattern features
        features['year_mod_2'] = year % 2
        features['year_mod_3'] = year % 3
        features['year_mod_4'] = year % 4
        
        # Trend features (if historical data available)
        if 'years_appeared' in question:
            years = question.get('years_appeared', [])
            if len(years) >= 2:
                # Calculate trend (increasing/decreasing)
                recent_count = sum(1 for y in years if y >= current_year - 3)
                older_count = len(years) - recent_count
                features['trend_ratio'] = recent_count / older_count if older_count > 0 else 1.0
                
                # Calculate year gaps
                if len(years) >= 3:
                    sorted_years = sorted(years)
                    gaps = [sorted_years[i+1] - sorted_years[i] for i in range(len(sorted_years)-1)]
                    features['avg_gap'] = np.mean(gaps) if gaps else 2.0
                    features['gap_std'] = np.std(gaps) if len(gaps) > 1 else 0.0
                    features['is_due'] = 1.0 if (current_year - sorted_years[-1]) >= features['avg_gap'] else 0.0
        
        # Combined features
        features['difficulty_recency'] = features['difficulty_score'] * features['recency']
        features['frequency_recency'] = features['frequency'] * features['recency']
        features['marks_recency'] = features['marks_normalized'] * features['recency']
        
        return features
    
    def _get_subject_complexity(self, subject: str) -> float:
        """Get complexity score for a subject"""
        complexity_scores = {
            'Quantum Computing for Machine Learning': 0.9,
            'Formal Language and Automata Theory': 0.8,
            'Design and Analysis of Algorithms': 0.8,
            'Computer Organization and Architecture': 0.7,
            'Database Management Systems': 0.6,
            'Operating Systems': 0.7,
            'Computer Networks': 0.7,
            'Software Engineering': 0.5,
            'Web Technologies': 0.4,
            'Probability and Statistics': 0.6,
            'Introduction to Machine Learning': 0.6,
            'Image Processing': 0.7,
            'Principles of Artificial Intelligence': 0.7,
            'Web Programming': 0.5,
            'UI/UX Design': 0.4,
            'Agile Software Development': 0.5,
            'Engineering Economics and Accountancy': 0.5,
            'Mathematical Foundations for Data Science and Security': 0.8,
            'Systems and Signal Processing': 0.7,
            'Extra and Co-Curricular Activities': 0.3
        }
        return complexity_scores.get(subject, 0.5)
    
    def prepare_training_data(self, questions: List[Dict[str, Any]], 
                             target_year: int) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare training data for prediction model
        
        Args:
            questions: List of question dictionaries
            target_year: Year to predict for
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        features_list = []
        targets = []
        
        for question in questions:
            current_year = question.get('year', target_year - 1)
            
            # Skip questions from future
            if current_year >= target_year:
                continue
            
            # Extract features using data up to current_year
            features = self.extract_features(question, current_year)
            
            # Determine if question appeared in target_year
            # This would require knowing actual appearances
            # For now, we'll use a proxy based on similar questions
            appeared_next_year = self._calculate_appearance_probability(question, target_year)
            
            features_list.append(features)
            targets.append(appeared_next_year)
        
        # Convert to DataFrame
        if not features_list:
            return pd.DataFrame(), pd.Series()
        
        df = pd.DataFrame(features_list)
        target_series = pd.Series(targets, name='appearance_probability')
        
        # Handle missing values
        df = df.fillna(0)
        
        # Store feature columns
        self.feature_columns = df.columns.tolist()
        
        return df, target_series
    
    def _calculate_appearance_probability(self, question: Dict, target_year: int) -> float:
        """
        Calculate probability of appearance in target year
        
        This is a simplified version. In practice, you'd need:
        1. Historical appearance patterns
        2. Similar question matches
        3. Topic trends
        """
        # Base probability based on frequency
        frequency = question.get('frequency', 1)
        base_prob = min(frequency / 5, 1.0)
        
        # Adjust based on recency
        year = question.get('year', target_year - 1)
        years_since = target_year - year
        recency_factor = 1.0 / (1 + years_since)
        
        # Adjust based on marks (higher marks questions appear less frequently)
        marks = question.get('marks', 0)
        marks_factor = 1.0 - (min(marks, 20) / 40)  # Max 20 marks assumed
        
        # Adjust based on difficulty
        difficulty = question.get('difficulty', 'medium')
        difficulty_factors = {'easy': 0.8, 'medium': 0.5, 'hard': 0.3}
        difficulty_factor = difficulty_factors.get(difficulty, 0.5)
        
        # Calculate final probability
        probability = base_prob * recency_factor * marks_factor * difficulty_factor
        
        return min(probability, 1.0)
    
    def train(self, questions: List[Dict[str, Any]], 
              prediction_horizon: int = 1,
              test_size: float = 0.2,
              random_state: int = 42) -> Dict[str, Any]:
        """
        Train the prediction model
        
        Args:
            questions: Historical question data
            prediction_horizon: Years ahead to predict
            test_size: Proportion for test split
            random_state: Random seed
            
        Returns:
            Training results
        """
        # Group questions by year
        questions_by_year = defaultdict(list)
        for q in questions:
            year = q.get('year', 0)
            if year > 0:
                questions_by_year[year].append(q)
        
        if len(questions_by_year) < 3:
            logger.warning("Insufficient historical data for prediction model")
            return {"error": "Insufficient historical data"}
        
        # Prepare training data for each year
        all_features = []
        all_targets = []
        
        years = sorted(questions_by_year.keys())
        for i, year in enumerate(years):
            if i + prediction_horizon >= len(years):
                break
            
            # Questions from current year
            current_questions = questions_by_year[year]
            target_year = years[i + prediction_horizon]
            
            # Questions from target year (for labeling)
            target_questions = questions_by_year.get(target_year, [])
            
            # Create question IDs for matching
            current_ids = {self._create_question_id(q) for q in current_questions}
            target_ids = {self._create_question_id(q) for q in target_questions}
            
            # Prepare features for current questions
            for question in current_questions:
                features = self.extract_features(question, year)
                
                # Check if similar question appears in target year
                q_id = self._create_question_id(question)
                appeared = 1.0 if q_id in target_ids else 0.0
                
                all_features.append(features)
                all_targets.append(appeared)
        
        if not all_features:
            return {"error": "Could not prepare training data"}
        
        # Convert to DataFrame
        df = pd.DataFrame(all_features)
        targets = pd.Series(all_targets)
        
        # Fill missing values
        df = df.fillna(0)
        
        # Ensure all columns are numeric
        df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
        
        # Split data (time-series aware)
        split_idx = int(len(df) * (1 - test_size))
        X_train = df.iloc[:split_idx]
        X_test = df.iloc[split_idx:]
        y_train = targets.iloc[:split_idx]
        y_test = targets.iloc[split_idx:]
        
        # Scale features
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Select and train model
        model = self._create_model()
        
        logger.info(f"Training {self.model_type} model on {len(X_train)} samples...")
        model.fit(X_train_scaled, y_train)
        
        # Predict and evaluate
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled) if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Store model
        self.models[prediction_horizon] = model
        self.is_trained = True
        
        # Feature importance
        feature_importance = {}
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            feature_importance = dict(zip(df.columns, importance))
            feature_importance = dict(sorted(
                feature_importance.items(),
                key=lambda x: x[1],
                reverse=True
            ))
        
        results = {
            "model_type": self.model_type,
            "prediction_horizon": prediction_horizon,
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "mse": mse,
            "mae": mae,
            "r2_score": r2,
            "feature_importance": feature_importance,
            "actual_vs_predicted": {
                "actual": y_test.tolist()[:20],
                "predicted": y_pred.tolist()[:20]
            }
        }
        
        logger.info(f"Prediction model trained. R²: {r2:.3f}, MAE: {mae:.3f}")
        return results
    
    def _create_model(self):
        """Create model instance based on model_type"""
        if self.model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "xgboost":
            return xgb.XGBRegressor(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "lightgbm":
            return lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=10,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "linear":
            return LinearRegression()
        elif self.model_type == "ridge":
            return Ridge(alpha=1.0)
        elif self.model_type == "svr":
            return SVR(kernel='rbf', C=1.0, gamma='scale')
        elif self.model_type == "neural_network":
            return MLPRegressor(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                max_iter=1000,
                random_state=42
            )
        else:
            return RandomForestRegressor(n_estimators=100, random_state=42)
    
    def _create_question_id(self, question: Dict) -> str:
        """Create a unique ID for question matching"""
        text = question.get('text', '') or question.get('clean_text', '')
        topic = question.get('topic', '')
        marks = question.get('marks', 0)
        
        # Create hash from key components
        import hashlib
        id_string = f"{text[:50]}_{topic}_{marks}"
        return hashlib.md5(id_string.encode()).hexdigest()[:12]
    
    def predict_question_probability(self, question: Dict[str, Any], 
                                    target_year: int) -> float:
        """
        Predict probability of question appearing in target year
        
        Args:
            question: Question dictionary
            target_year: Year to predict for
            
        Returns:
            Probability (0-1)
        """
        if not self.is_trained or 1 not in self.models:
            # Fallback to simple prediction
            return self._calculate_appearance_probability(question, target_year)
        
        try:
            # Extract features
            current_year = datetime.now().year
            features = self.extract_features(question, current_year)
            
            # Convert to DataFrame
            features_df = pd.DataFrame([features])
            features_df = features_df.fillna(0)
            
            # Ensure all columns are present
            for col in self.feature_columns:
                if col not in features_df.columns:
                    features_df[col] = 0
            
            # Reorder columns
            features_df = features_df[self.feature_columns]
            
            # Scale features
            features_scaled = self.scaler.transform(features_df)
            
            # Predict using 1-year horizon model
            probability = self.models[1].predict(features_scaled)[0]
            
            # Clip to 0-1 range
            return max(0.0, min(1.0, probability))
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return self._calculate_appearance_probability(question, target_year)
    
    def predict_topic_trends(self, questions: List[Dict[str, Any]], 
                            target_year: int) -> Dict[str, float]:
        """
        Predict topic trends for target year
        
        Args:
            questions: Historical question data
            target_year: Year to predict for
            
        Returns:
            Dictionary of topic probabilities
        """
        # Group questions by topic
        topic_questions = defaultdict(list)
        for q in questions:
            topic = q.get('topic', 'Unknown')
            if topic:
                topic_questions[topic].append(q)
        
        # Predict for each topic
        topic_probabilities = {}
        for topic, topic_qs in topic_questions.items():
            if not topic_qs:
                continue
            
            # Calculate average probability for topic questions
            probabilities = []
            for q in topic_qs:
                prob = self.predict_question_probability(q, target_year)
                probabilities.append(prob)
            
            if probabilities:
                topic_probabilities[topic] = np.mean(probabilities)
        
        # Normalize probabilities
        if topic_probabilities:
            max_prob = max(topic_probabilities.values())
            if max_prob > 0:
                topic_probabilities = {
                    k: v / max_prob 
                    for k, v in topic_probabilities.items()
                }
        
        return dict(sorted(
            topic_probabilities.items(),
            key=lambda x: x[1],
            reverse=True
        ))
    
    def generate_predictions(self, questions: List[Dict[str, Any]], 
                           target_year: int, 
                           top_n: int = 20) -> List[Dict[str, Any]]:
        """
        Generate top N predicted questions for target year
        
        Args:
            questions: Historical questions
            target_year: Year to predict for
            top_n: Number of top predictions to return
            
        Returns:
            List of predicted questions with probabilities
        """
        # Calculate probabilities for all questions
        predictions = []
        for question in questions:
            probability = self.predict_question_probability(question, target_year)
            
            predictions.append({
                **question,
                'prediction_probability': probability,
                'prediction_confidence': self._calculate_confidence(question, probability),
                'prediction_rank': 0  # Will be set after sorting
            })
        
        # Sort by probability descending
        predictions.sort(key=lambda x: x['prediction_probability'], reverse=True)
        
        # Add ranks
        for i, pred in enumerate(predictions[:top_n]):
            pred['prediction_rank'] = i + 1
        
        return predictions[:top_n]
    
    def _calculate_confidence(self, question: Dict, probability: float) -> float:
        """Calculate confidence score for prediction"""
        confidence = probability
        
        # Boost confidence for high-frequency questions
        frequency = question.get('frequency', 1)
        if frequency > 3:
            confidence *= 1.2
        
        # Boost confidence for recent questions
        year = question.get('year', 0)
        if year >= datetime.now().year - 2:
            confidence *= 1.1
        
        # Reduce confidence for very old questions
        if year <= datetime.now().year - 5:
            confidence *= 0.8
        
        return min(confidence, 1.0)
    
    def train_time_series_model(self, questions: List[Dict[str, Any]], 
                               topic: Optional[str] = None) -> Dict[str, Any]:
        """
        Train time series model for trend prediction
        
        Args:
            questions: Historical question data
            topic: Optional specific topic
            
        Returns:
            Time series model results
        """
        # Filter questions by topic if specified
        if topic:
            questions = [q for q in questions if q.get('topic') == topic]
        
        # Group by year
        yearly_counts = defaultdict(int)
        for q in questions:
            year = q.get('year', 0)
            if year > 0:
                yearly_counts[year] += 1
        
        if len(yearly_counts) < 5:
            return {"error": "Insufficient time series data"}
        
        # Create time series
        years = sorted(yearly_counts.keys())
        counts = [yearly_counts[y] for y in years]
        
        # Prepare data for Prophet
        prophet_data = pd.DataFrame({
            'ds': [f'{y}-01-01' for y in years],
            'y': counts
        })
        
        # Train Prophet model
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        
        model.fit(prophet_data)
        
        # Make future predictions
        future_years = 3
        future = model.make_future_dataframe(periods=future_years, freq='Y')
        forecast = model.predict(future)
        
        # Store model
        self.time_series_model = model
        
        # Extract components
        trend = forecast[['ds', 'trend']].tail(future_years + 5).to_dict('records')
        seasonal = forecast[['ds', 'yearly']].tail(365 * 3).to_dict('records')
        
        results = {
            "model": "prophet",
            "historical_years": len(years),
            "future_predictions": forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(future_years).to_dict('records'),
            "trend_component": trend,
            "seasonal_component": seasonal,
            "changepoints": model.changepoints.tolist() if hasattr(model, 'changepoints') else [],
            "metrics": {
                "mae": np.mean(np.abs(counts - forecast['yhat'].iloc[:len(counts)])),
                "rmse": np.sqrt(np.mean((counts - forecast['yhat'].iloc[:len(counts)])**2))
            }
        }
        
        return results
    
    def save_model(self, output_dir: Path):
        """Save trained models to disk"""
        if not self.is_trained:
            logger.warning("No trained models to save")
            return
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save main models
        models_path = output_dir / "prediction_models.pkl"
        with open(models_path, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'model_type': self.model_type,
                'is_trained': self.is_trained
            }, f)
        
        # Save time series model if exists
        if hasattr(self, 'time_series_model'):
            ts_path = output_dir / "time_series_model.pkl"
            with open(ts_path, 'wb') as f:
                pickle.dump(self.time_series_model, f)
        
        logger.info(f"Prediction models saved to {output_dir}")
    
    def load_model(self, model_path: Path):
        """Load trained models from disk"""
        try:
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.models = model_data['models']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            self.model_type = model_data.get('model_type', 'random_forest')
            self.is_trained = model_data.get('is_trained', False)
            
            logger.info(f"Prediction model loaded from {model_path}")
            
        except Exception as e:
            logger.error(f"Failed to load prediction model: {e}")