import torch
import torch.nn.functional as F


def get_model_predictions(model, images):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits, _ = model(images)
            probabilities = torch.softmax(logits, dim=1)
    finally:
        model.train(was_training)
    return probabilities


def regularize_labels(probabilities, mask_ratio):
    """Eq. 7: subtract r from the argmax class, add r/c to every class."""
    mask_ratio = torch.as_tensor(
        mask_ratio, dtype=probabilities.dtype, device=probabilities.device
    ).reshape(-1, 1)
    num_classes = probabilities.size(1)

    labels = probabilities + mask_ratio / num_classes
    top = probabilities.argmax(dim=1, keepdim=True)
    labels = labels.scatter_add(1, top, -mask_ratio)

    labels = labels.clamp(min=0)
    return labels / labels.sum(dim=1, keepdim=True)


def soft_cross_entropy(logits, soft_targets):
    """Eq. 8 with probability targets."""
    return -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()