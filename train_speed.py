"""
Speed Classification Model

This script trains a classifier to detect speed modifications in speech.
Speed changes affect both pitch and duration, making them easier to detect
than tempo-only changes.

The model compares Random Forest and SVM classifiers, selecting the best
performer through systematic grid search with cross-validation.

Training time: Approximately ~1-2 minutes on modern hardware (My device - Macbook M4 Pro).
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.model_selection import GridSearchCV

#Number of frequency channels in the filterbank features
N_CHANNELS = 64

def extract_enhanced_features(X: np.ndarray) -> np.ndarray:
    """
    Extract enhanced features from filterbank for speed classification.
    
    Speed changes affect both pitch (frequency) and duration (time), so we
    extract features that capture both aspects:
    - Statistical summaries per frequency channel (mean, std, max, min, etc.)
    - Temporal changes (deltas between frames)
    - Temporal segments (how energy evolves over time)
    - Percentiles (robust distribution measures)
    
    Args:
        X: Flattened filterbank features, shape (n_samples, 6464)
           where 6464 = 64 channels × 101 time frames
    
    Returns:
        Enhanced feature vectors with ~1,728 dimensions per sample
    """
    n_samples = X.shape[0]
    
    #Reshape from flat array to 2D time-frequency representation
    #Shape becomes: (n_samples, 64 frequency channels, 101 time frames)
    X_reshaped = X.reshape(n_samples, N_CHANNELS, -1)
    n_frames = X_reshaped.shape[2]
    
    feature_list = []
    
    #1.Global statistics for each frequency channel
    #These capture the overall spectral content
    features_mean = np.mean(X_reshaped, axis=2)      # Average energy per channel
    features_std = np.std(X_reshaped, axis=2)        # Variability per channel
    features_max = np.max(X_reshaped, axis=2)        # Peak energy per channel
    features_min = np.min(X_reshaped, axis=2)        # Minimum energy per channel
    features_median = np.median(X_reshaped, axis=2)  # Robust center measure
    features_range = features_max - features_min     # Dynamic range per channel
    
    feature_list.extend([features_mean, features_std, features_max, 
                        features_min, features_median, features_range])
    
    #2.Delta features - capture how energy changes frame-to-frame
    #This helps detect the rate of change, which differs for speed modifications
    deltas = np.diff(X_reshaped, axis=2)
    delta_mean_abs = np.mean(np.abs(deltas), axis=2)  # Average rate of change
    delta_std = np.std(deltas, axis=2)                 # Variability of changes
    
    feature_list.extend([delta_mean_abs, delta_std])
    
    #3.Temporal segments - divide signal into 4 parts
    #This captures how energy evolves from beginning to end of utterance
    n_segments = 4
    segment_size = n_frames // n_segments
    for i in range(n_segments):
        start_idx = i * segment_size
        end_idx = start_idx + segment_size if i < n_segments - 1 else n_frames
        # Get average energy in this time segment
        segment_mean = np.mean(X_reshaped[:, :, start_idx:end_idx], axis=2)
        feature_list.append(segment_mean)
    
    #4.Percentiles - robust alternatives to min/max
    #Less sensitive to outliers than min/max
    features_p25 = np.percentile(X_reshaped, 25, axis=2)  # 25th percentile
    features_p75 = np.percentile(X_reshaped, 75, axis=2)  # 75th percentile
    
    feature_list.extend([features_p25, features_p75])
    
    #Combine all features into a single vector per sample
    features = np.concatenate(feature_list, axis=1)
    
    return features


def train(data_file: Path, model_file: Path) -> None:
    """
    Train the speed classification model.
    
    This function:
    1. Loads the training data
    2. Tests both Random Forest and SVM with grid search
    3. Selects the best performing model
    4. Trains the final model on all training data
    5. Saves the model to disk
    
    Args:
        data_file: Path to training data (joblib format)
        model_file: Path where trained model will be saved
    """
    
    #Create output directory if it doesn't exist
    if not model_file.parent.exists():
        model_file.parent.mkdir(parents=True)

    #Load training data from joblib file
    train_data = joblib.load(data_file)
    X_train = train_data["features"]  # Feature matrix
    y_train = train_data["target"]    # Class labels (0-4)

    #Print basic information about the data
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Class distribution: {np.bincount(y_train.astype(int))}")
    
    print("\n" + "="*60)
    print("TESTING CLASSIFIERS")
    print("="*60)
    
    #Create the feature extraction and scaling pipeline
    #This will be shared by both Random Forest and SVM
    base_pipeline = [
        ('feature_extraction', FunctionTransformer(
            extract_enhanced_features,
            validate=False
        )),
        ('scaler', StandardScaler()),  # Normalize features (important for SVM)
    ]
    
    #-------- Test 1: Random Forest --------
    print("\n1. Testing Random Forest...")
    print("   Random Forest is an ensemble of decision trees.")
    print("   It's robust to overfitting and handles high-dimensional data well.")
    
    rf_pipeline = Pipeline(base_pipeline + [
        ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
    ])
    
    #Hyperparameters to try for Random Forest
    rf_params = {
        'classifier__n_estimators': [150, 200],      # Number of trees
        'classifier__max_depth': [20, 25, None],     # Maximum tree depth
        'classifier__min_samples_split': [2, 5],     # Min samples to split a node
    }
    
    #Grid search with 5-fold cross-validation
    rf_grid = GridSearchCV(rf_pipeline, rf_params, cv=5, scoring='accuracy', 
                           n_jobs=-1, verbose=1)
    rf_grid.fit(X_train, y_train)
    rf_score = rf_grid.best_score_
    print(f"   Best RF score: {rf_score*100:.2f}%")
    
    #-------- Test 2: Support Vector Machine --------
    print("\n2. Testing SVM...")
    print("   SVM finds the optimal decision boundary between classes.")
    print("   RBF kernel allows it to learn non-linear patterns.")
    
    svm_pipeline = Pipeline(base_pipeline + [
        ('classifier', SVC(random_state=42))
    ])
    
    #Hyperparameters to try for SVM
    svm_params = {
        'classifier__C': [1, 10, 50, 100],           # Regularization strength
        'classifier__gamma': ['scale', 0.01, 0.1],   # Kernel coefficient
        'classifier__kernel': ['rbf']                # Radial basis function kernel
    }
    
    #Grid search with 5-fold cross-validation
    svm_grid = GridSearchCV(svm_pipeline, svm_params, cv=5, scoring='accuracy',
                            n_jobs=-1, verbose=1)
    svm_grid.fit(X_train, y_train)
    svm_score = svm_grid.best_score_
    print(f"   Best SVM score: {svm_score*100:.2f}%")
    
    #-------- Select Best Model --------
    #Compare the two models and choose the winner
    if rf_score > svm_score:
        print(f"\n✓ Random Forest performs better ({rf_score*100:.2f}% vs {svm_score*100:.2f}%)")
        best_model = rf_grid.best_estimator_
        best_params = rf_grid.best_params_
        best_score = rf_score
        model_type = "Random Forest"
    else:
        print(f"\n✓ SVM performs better ({svm_score*100:.2f}% vs {rf_score*100:.2f}%)")
        best_model = svm_grid.best_estimator_
        best_params = svm_grid.best_params_
        best_score = svm_score
        model_type = "SVM"
    
    #Print summary of best model
    print(f"\n" + "="*60)
    print(f"TRAINING COMPLETE")
    print(f"="*60)
    print(f"Best classifier: {model_type}")
    print(f"Best parameters: {best_params}")
    print(f"Best cross-validation score: {best_score*100:.2f}%")
    print(f"="*60)
    
    #Save the best model to disk
    joblib.dump(best_model, model_file)
    
    #Check that model size is within the 80 MB limit
    import os
    model_size_mb = os.path.getsize(model_file) / (1024 * 1024)
    print(f"\nModel saved to: {model_file}")
    print(f"Model size: {model_size_mb:.2f} MB")
    
    if model_size_mb > 80:
        print("⚠️  WARNING: Model exceeds 80 MB limit!")
    else:
        print("✓ Model size is within the 80 MB limit")


if __name__ == "__main__":
    #Set up command-line argument parsing
    parser = argparse.ArgumentParser(
        description="Train improved speed classification model"
    )
    parser.add_argument(
        "data_file",
        type=Path,
        help="Path to training data file (joblib format)",
    )
    parser.add_argument(
        "model_file",
        type=Path,
        help="Path to save trained model (joblib format)",
    )
    args = parser.parse_args()

    #Run the training process
    train(args.data_file, args.model_file)