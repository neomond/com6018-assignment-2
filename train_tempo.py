"""
Tempo Classification Model

This script trains a classifier to detect tempo modifications in speech.
Tempo changes only affect duration while preserving pitch, making this a
more challenging task than speed classification.

The model compares Random Forest and Gradient Boosting classifiers,
using 3-fold cross-validation for efficient yet reliable validation.

Training time: Approximately ~12-15 minutes on modern hardware (My device - Macbook M4 Pro).
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.model_selection import cross_val_score

#Number of frequency channels in the filterbank features
N_CHANNELS = 64


def extract_simple_temporal_features(X: np.ndarray) -> np.ndarray:
    """
    Extract temporal features optimized for tempo detection.
    
    Since tempo changes preserve pitch but alter duration, we focus on
    capturing temporal patterns rather than spectral content:
    - Basic statistics (mean, std)
    - 8-segment temporal pooling (preserves timing information)
    - Delta features (captures rate of change)
    - Energy envelope (detects rhythm patterns)
    
    The key insight: We need to preserve temporal structure, not collapse it
    through excessive averaging.
    
    Args:
        X: Flattened filterbank features, shape (n_samples, 6464)
           where 6464 = 64 channels x 101 time frames
    
    Returns:
        Feature vectors with ~650 dimensions per sample
    """
    n_samples = X.shape[0]
    
    #Reshape from flat array to 2D time-frequency representation
    #Shape becomes: (n_samples, 64 frequency channels, 101 time frames)
    X_reshaped = X.reshape(n_samples, N_CHANNELS, -1)
    n_frames = X_reshaped.shape[2]
    
    feature_list = []
    
    #1. Basic statistics per frequency channel
    #These provide a baseline summary of the spectral content
    feature_list.append(np.mean(X_reshaped, axis=2))  # Average energy
    feature_list.append(np.std(X_reshaped, axis=2))   # Energy variability
    
    #2. Temporal pooling - divide into 8 segments
    #This is crucial for tempo detection: more segments = more temporal detail
    #We split the 1-second utterance into 8 parts (~125ms each)
    n_segments = 8
    segment_size = n_frames // n_segments
    
    for i in range(n_segments):
        #Calculate start and end indices for this segment
        start = i * segment_size
        end = start + segment_size if i < n_segments - 1 else n_frames
        
        #Get average energy in this time segment
        #This captures how energy evolves from start to end
        segment_mean = np.mean(X_reshaped[:, :, start:end], axis=2)
        feature_list.append(segment_mean)
    
    #3. Delta features - frame-to-frame changes
    #These capture how quickly energy changes, which differs for tempo modifications
    deltas = np.diff(X_reshaped, axis=2)
    feature_list.append(np.mean(np.abs(deltas), axis=2))  # Average change magnitude
    feature_list.append(np.std(deltas, axis=2))            # Variability of changes
    
    #4. Energy envelope - sum across all frequencies
    #This gives us a 1D representation of energy over time (rhythm pattern)
    energy = np.sum(X_reshaped, axis=1)  # Shape: (n_samples, n_frames)
    energy_mean = np.mean(energy, axis=1, keepdims=True)  # Overall energy level
    energy_std = np.std(energy, axis=1, keepdims=True)    # Energy variability
    
    feature_list.extend([energy_mean, energy_std])
    
    #Combine all features into a single vector per sample
    features = np.concatenate(feature_list, axis=1)
    
    return features


def train(data_file: Path, model_file: Path) -> None:
    """
    Train the tempo classification model.
    
    This function:
    1. Loads the training data
    2. Tests Random Forest and Gradient Boosting with 3-fold CV
    3. Selects the best performing model
    4. Trains the final model on all training data
    5. Saves the model to disk
    
    We use 3-fold CV (instead of 5-fold) to balance thorough validation
    with reasonable training time.
    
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
    print(f"Class distribution: {np.bincount(y_train.astype(int))}\n")
    
    #Define the two classifiers we'll compare
    classifiers = {
        'Random Forest (n=300)': RandomForestClassifier(
            n_estimators=300,       #300 trees in the forest
            max_depth=25,           #Maximum tree depth
            min_samples_split=2,    #Minimum samples to split a node
            min_samples_leaf=1,     #Minimum samples in a leaf
            random_state=42,        #For reproducibility
            n_jobs=-1               #Use all CPU cores
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200,       #200 boosting iterations
            max_depth=5,            #Shallow trees (helps avoid overfitting)
            learning_rate=0.1,      #How much each tree contributes
            random_state=42         #For reproducibility
        ),
    }
    
    #Track the best performing model
    best_score = 0
    best_model = None
    best_name = None
    
    print("="*60)
    print("TESTING CLASSIFIERS WITH 3-FOLD CV")
    print("="*60)
    
    #Test each classifier
    for name, clf in classifiers.items():
        print(f"\nTesting {name}...")
        
        #Create a pipeline: feature extraction → scaling → classification
        pipeline = Pipeline([
            ('feature_extraction', FunctionTransformer(
                extract_simple_temporal_features,
                validate=False
            )),
            ('scaler', StandardScaler()),   #Normalize features
            ('classifier', clf)             #The classifier itself
        ])
        
        #Perform 3-fold cross-validation
        #This trains 3 times on different data splits to estimate performance
        scores = cross_val_score(
            pipeline, X_train, y_train, 
            cv=3,        #3-fold cross-validation
            n_jobs=-1,   #Use all CPU cores
            verbose=0
        )
        
        #Calculate average performance and standard deviation
        mean_score = scores.mean()
        std_score = scores.std()
        
        print(f"   Score: {mean_score*100:.2f}% (±{std_score*100:.2f}%)")
        
        #Keep track of the best performer
        if mean_score > best_score:
            best_score = mean_score
            best_model = pipeline
            best_name = name
    
    #Print which classifier won
    print(f"\n" + "="*60)
    print(f"BEST: {best_name}")
    print(f"Score: {best_score*100:.2f}%")
    print(f"="*60)
    
    #Train the best model on All training data
    #(CV only used subsets for validation; now we train on everything)
    print(f"\nTraining {best_name} on full training set...")
    best_model.fit(X_train, y_train)
    
    #Save the trained model
    joblib.dump(best_model, model_file)
    
    #Check that model size is within the 80 MB limit
    import os
    model_size_mb = os.path.getsize(model_file) / (1024 * 1024)
    print(f"\nModel saved to: {model_file}")
    print(f"Model size: {model_size_mb:.2f} MB")
    
    if model_size_mb > 80:
        print("⚠️ WARNING: Model exceeds 80 MB limit!")
    else:
        print("✓ Model size is within the 80 MB limit")


if __name__ == "__main__":
    #Set up command-line argument parsing
    parser = argparse.ArgumentParser(
        description="Train tempo classification model"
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