from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, accuracy_score
import matplotlib.pyplot as plt
import os

def evaluate_models(models, X_test, y_test):

    os.makedirs("output", exist_ok=True)

    best_model = None
    best_score = 0

    for name, model in models.items():

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        print(f"\n{name} Accuracy: {acc:.2f}")

        # Save confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.title(f"{name} - Confusion Matrix")
        plt.savefig(f"output/{name.replace(' ','_')}_cm.png")
        plt.close()

        # ROC Curve (only if predict_proba exists)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:,1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            plt.figure()
            plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
            plt.plot([0,1], [0,1], linestyle='--')
            plt.title(f"{name} - ROC Curve")
            plt.legend()
            plt.savefig(f"output/{name.replace(' ','_')}_roc.png")
            plt.close()

        if acc > best_score:
            best_score = acc
            best_model = name

    print(f"\nBest Model: {best_model} with accuracy {best_score:.2f}")