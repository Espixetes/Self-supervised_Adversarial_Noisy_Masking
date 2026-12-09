
import torch
import torch.nn.functional as F


def generate_cam(model, images, class_idx=None):
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            logits, features = model(images)
            if class_idx is None:
                class_idx = logits.argmax(dim=1)
            else:
                class_idx = torch.as_tensor(class_idx,device=logits.device,dtype=torch.long)

                if class_idx.ndim == 0:
                    class_idx = class_idx.expand(images.size(0))

            weights = model.linear.weight[class_idx]

            cam = torch.sum(features * weights[:, :, None, None], dim=1)   # no ReLU
            cam_min = cam.amin(dim=(1, 2), keepdim=True)
            cam_max = cam.amax(dim=(1, 2), keepdim=True)
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

            cam = F.interpolate(cam.unsqueeze(1), size=(32, 32),
                    mode="bilinear", align_corners=False).squeeze(1)

            flat = cam.flatten(start_dim=1)
            max_idx = flat.argmax(dim=1)
            min_idx = flat.argmin(dim=1)
            width = cam.shape[2]
            max_coords = torch.stack([max_idx // width, max_idx % width], dim=1)
            min_coords = torch.stack([min_idx // width, min_idx % width], dim=1)

            cam = cam.unsqueeze(1)

            cam = F.interpolate(cam,size=(32, 32),mode="bilinear",align_corners=False)

    finally:
       
        model.train(was_training)

    return cam.squeeze(1), max_coords, min_coords
