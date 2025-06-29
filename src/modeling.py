import os
import joblib  # --- for saving model weights
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, log_loss, roc_curve
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

from src.config import SEED

class BaseModelTrainer:
    """
    Base class for training ML models using grid search with support for:
    - SMOTE oversampling
    - Iterative training (if applicable)
    - Saving best weights and parameters
    - Evaluating and plotting performance
    """
    def __init__(self, model_class, param_grid, model_name="model", save_dir="weights"):
        self.model_class = model_class
        self.param_grid = param_grid
        self.model_name = model_name
        self.save_dir = save_dir

        self.best_params = None
        self.best_model = None
        self.best_history = {"train_loss": [], "valid_loss": []}
        self.best_metrics = {}

        # --- Define subdirectories
        self.params_dir = os.path.join(self.save_dir, "params")
        self.weights_dir = os.path.join(self.save_dir, "weights")
        self.valid_dir = os.path.join(self.weights_dir, "for_valid")
        self.test_dir = os.path.join(self.weights_dir, "for_test")

        # --- Ensure all required directories exist
        os.makedirs(self.params_dir, exist_ok=True)
        os.makedirs(self.valid_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)

    def model_supports_iteration(self):
        name = self.model_name.lower().replace("_", "")
        return name in ["linear", "sgd", "logistic", "logisticregression"]

    def train_with_validation(self, X_train, y_train, X_valid, y_valid, scoring=f1_score):
        """Grid search over parameters and train using best config on train+valid sets"""
        best_score = -np.inf
        best_params = None

        # --- Preprocessing for linear models
        if isinstance(self, LinearModelTrainer):
            X_train_scaled = self.scale_data(X_train, fit=True)
            X_valid_scaled = self.scale_data(X_valid, fit=False)
            X_train_smote, y_train_smote = self.apply_smote(X_train_scaled, y_train, random_state=SEED)
            X_train_for_grid = X_train_smote
            X_valid_for_grid = X_valid_scaled
        else:
            X_train_smote, y_train_smote = self.apply_smote(X_train, y_train, random_state=SEED)
            X_train_for_grid = X_train_smote
            X_valid_for_grid = X_valid

        # --- Grid search loop
        for params in tqdm(self.param_grid, desc=f"Grid Search {self.model_name}"):
            model = self.model_class(**params)
            model.fit(X_train_for_grid, y_train_smote)
            y_valid_pred = model.predict(X_valid_for_grid)
            score = scoring(y_valid, y_valid_pred)
            if score > best_score:
                best_score = score
                best_params = params

        self.best_params = best_params
        self._save_params(best_params)  # --- Save best hyperparameters

        max_iter = self.best_params.get("max_iter", 100)
        self.best_model = self.model_class(**self.best_params)
        self.best_history = {"train_loss": [], "valid_loss": []}

        # --- If model supports iterative fitting (e.g. SGD)
        if self.model_supports_iteration():
            if hasattr(self.best_model, "partial_fit"):
                for i in range(max_iter):
                    if i == 0:
                        self.best_model.partial_fit(X_train_for_grid, y_train_smote, classes=np.unique(y_train))
                    else:
                        self.best_model.partial_fit(X_train_for_grid, y_train_smote)

                    if hasattr(self.best_model, "predict_proba"):
                        train_proba = self.best_model.predict_proba(X_train_for_grid)[:, 1]
                        valid_proba = self.best_model.predict_proba(X_valid_for_grid)[:, 1]
                        train_loss = log_loss(y_train_smote, train_proba)
                        valid_loss = log_loss(y_valid, valid_proba)
                    else:
                        train_loss = None
                        valid_loss = None

                    self.best_history["train_loss"].append(train_loss)
                    self.best_history["valid_loss"].append(valid_loss)

            elif "warm_start" in self.best_model.get_params():
                for i in range(max_iter):
                    self.best_model.set_params(max_iter=i + 1, warm_start=True)
                    self.best_model.fit(X_train_for_grid, y_train_smote)

                    if hasattr(self.best_model, "predict_proba"):
                        train_proba = self.best_model.predict_proba(X_train_for_grid)[:, 1]
                        valid_proba = self.best_model.predict_proba(X_valid_for_grid)[:, 1]
                        train_loss = log_loss(y_train_smote, train_proba)
                        valid_loss = log_loss(y_valid, valid_proba)
                    else:
                        train_loss = None
                        valid_loss = None

                    self.best_history["train_loss"].append(train_loss)
                    self.best_history["valid_loss"].append(valid_loss)

        else:
            self.best_model.fit(X_train_for_grid, y_train_smote)

            if hasattr(self.best_model, "predict_proba"):
                train_proba = self.best_model.predict_proba(X_train_for_grid)[:, 1]
                valid_proba = self.best_model.predict_proba(X_valid_for_grid)[:, 1]
                train_loss = log_loss(y_train_smote, train_proba)
                valid_loss = log_loss(y_valid, valid_proba)
            else:
                train_loss = None
                valid_loss = None

            self.best_history["train_loss"].append(train_loss)
            self.best_history["valid_loss"].append(valid_loss)

        self._save_weights(self.best_model, mode="for_valid")  # --- Save model weights

        y_train_pred = self.best_model.predict(X_train_for_grid)
        y_valid_pred = self.best_model.predict(X_valid_for_grid)

        y_train_proba = self.best_model.predict_proba(X_train_for_grid)[:, 1] if hasattr(self.best_model, "predict_proba") else None
        y_valid_proba = self.best_model.predict_proba(X_valid_for_grid)[:, 1] if hasattr(self.best_model, "predict_proba") else None

        self.best_metrics = {
            "train_f1": f1_score(y_train_smote, y_train_pred),
            "valid_f1": f1_score(y_valid, y_valid_pred),
            "train_precision": precision_score(y_train_smote, y_train_pred),
            "valid_precision": precision_score(y_valid, y_valid_pred),
            "train_recall": recall_score(y_train_smote, y_train_pred),
            "valid_recall": recall_score(y_valid, y_valid_pred),
            "train_auc": roc_auc_score(y_train_smote, y_train_proba) if y_train_proba is not None else None,
            "valid_auc": roc_auc_score(y_valid, y_valid_proba) if y_valid_proba is not None else None,
            "train_log_loss": log_loss(y_train_smote, y_train_proba) if y_train_proba is not None else None,
            "valid_log_loss": log_loss(y_valid, y_valid_proba) if y_valid_proba is not None else None
        }

    def evaluate_on_test(self, X_train, y_train, X_valid, y_valid, X_test, y_test):
        """Evaluate best model on test set after refitting on combined train+valid"""
        X_combined = np.vstack([X_train, X_valid])
        y_combined = np.hstack([y_train, y_valid])

        if isinstance(self, LinearModelTrainer):
            X_combined_scaled = self.scale_data(X_combined, fit=True)
            X_test_scaled = self.scale_data(X_test, fit=False)
            X_combined_final, y_combined_final = self.apply_smote(X_combined_scaled, y_combined, random_state=SEED)
            X_test_final = X_test_scaled
        else:
            X_combined_final, y_combined_final = self.apply_smote(X_combined, y_combined, random_state=SEED)
            X_test_final = X_test

        self.best_model = self.model_class(**self.best_params)
        self.best_model.fit(X_combined_final, y_combined_final)

        self._save_params(self.best_model.get_params())  # --- Save test-time params
        self._save_weights(self.best_model, mode="for_test")              # --- Save test-time weights

        y_test_pred = self.best_model.predict(X_test_final)
        y_test_proba = self.best_model.predict_proba(X_test_final)[:, 1] if hasattr(self.best_model, "predict_proba") else None

        test_metrics = {
            "test_f1": f1_score(y_test, y_test_pred),
            "test_precision": precision_score(y_test, y_test_pred),
            "test_recall": recall_score(y_test, y_test_pred),
            "test_auc": roc_auc_score(y_test, y_test_proba) if y_test_proba is not None else None,
            "test_log_loss": log_loss(y_test, y_test_proba) if y_test_proba is not None else None
        }

        self.best_metrics.update(test_metrics)
        return test_metrics

    def _save_params(self, params):
        """Save best hyperparameters to disk"""
        save_path = os.path.join(self.params_dir, f"{self.model_name}_params.json")
        pd.Series(params).to_json(save_path, indent=4)

    def _save_weights(self, model, mode="for_valid"):
        """Save trained model weights to disk"""
        if mode == "for_valid":
            save_path = os.path.join(self.valid_dir, f"{self.model_name}_weights.pkl")
        elif mode == "for_test":
            save_path = os.path.join(self.test_dir, f"{self.model_name}_weights.pkl")
        else:
            raise ValueError(f"Unknown mode: {mode}")
        joblib.dump(model, save_path)

    def plot_loss_curve(self):
        """Plot training and validation loss curve (if supported)"""
        if self.best_history["train_loss"] and self.best_history["valid_loss"]:
            plt.figure(figsize=(10, 5))
            plt.plot(self.best_history["train_loss"], label="Train Log Loss")
            plt.plot(self.best_history["valid_loss"], label="Valid Log Loss")
            plt.xlabel("Iteration")
            plt.ylabel("Log Loss")
            plt.title(f"Loss Curve for {self.model_name} (Best Params)")
            plt.legend()
            plt.grid(True)
            plt.show()
        else:
            print("Loss history not available for plotting.")

    def plot_roc_curve(self, X, y):
        """Plot ROC curve for the trained model"""
        if self.best_model is None or not hasattr(self.best_model, "predict_proba"):
            print("ROC curve requires a model with predict_proba method.")
            return

        proba = self.best_model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, proba)

        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, label=f"{self.model_name} ROC-AUC = {roc_auc_score(y, proba):.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve - {self.model_name}")
        plt.legend()
        plt.grid(True)
        plt.show()

    def apply_smote(self, X, y, random_state=SEED):
        """Apply SMOTE oversampling to balance classes"""
        smote = SMOTE(random_state=random_state)
        X_smote, y_smote = smote.fit_resample(X, y)
        return X_smote, y_smote

class LinearModelTrainer(BaseModelTrainer):
    """Trainer class with scaling support for linear models"""
    def __init__(self, model_class, param_grid, model_name="Linear", save_dir="weights"):
        super().__init__(model_class, param_grid, model_name=model_name, save_dir=save_dir)
        self.scaler = StandardScaler()

    def scale_data(self, X, fit=True):
        """Scale features using StandardScaler"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        return X_scaled

class TreeModelTrainer(BaseModelTrainer):
    """Trainer class for tree-based models (no scaling)"""
    def __init__(self, model_class, param_grid, model_name="Tree",save_dir="weights"):
        super().__init__(model_class, param_grid, model_name=model_name, save_dir=save_dir)
