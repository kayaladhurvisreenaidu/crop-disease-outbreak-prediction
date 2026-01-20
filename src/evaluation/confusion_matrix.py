import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

def plot_confusion(y_true, y_pred, labels=None):
    disp = ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=labels, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()