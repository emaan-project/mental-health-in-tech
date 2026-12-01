from prepare_model_data import X, y
from model import TreatmentModel

# Create and train the model
model = TreatmentModel()

results = model.train(X, y)

# Display model results
print("\nMODEL RESULTS")
print("-------------------------")

print("Accuracy:", results["accuracy"])
print("F1 Score:", results["f1_score"])

print("\nConfusion Matrix:")
print(results["confusion_matrix"])

print("\nClassification Report:")
print(results["classification_report"])

print("\nTOP 10 IMPORTANT FEATURES:")
print(results["feature_importance"].head(10))