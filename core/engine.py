import paddle
from .metrics import classification_metrics


@paddle.no_grad()
def evaluate(model, loader):
    model.eval()
    truth, predicted, loss_sum = [], [], 0.0
    for images, labels in loader:
        logits = model(images)
        labels = labels.reshape([-1])
        loss = paddle.nn.functional.cross_entropy(logits, labels)
        loss_sum += float(loss.item()) * images.shape[0]
        truth.extend(labels.numpy().reshape(-1).tolist())
        predicted.extend(logits.argmax(axis=1).numpy().tolist())
    report = classification_metrics(truth, predicted)
    report['loss'] = loss_sum / len(truth)
    return report, truth, predicted
