import torch

def normalize_cam(cam):
    cam_min = cam.min()
    cam_max = cam.max()
    cam = cam - cam_min
    cam = cam / (cam_max - cam_min + 1e-8)
    return cam

def generate_cam(model, images, class_idx):
    model.eval()

    with torch.no_grad():
        logits, features = model(images)
        weights = model.linear.weight[class_idx]

        cam = torch.sum(features * weights[None, :, None, None],dim=1)
        cam = torch.relu(cam)
        
        cam_min = cam.amin(dim=(1, 2), keepdim=True)
        cam_max = cam.amax(dim=(1, 2), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        cam = cam.unsqueeze(1)

        cam = torch.nn.functional.interpolate(cam,size=(32, 32),mode="bilinear",align_corners=False)


    return cam.squeeze(1)