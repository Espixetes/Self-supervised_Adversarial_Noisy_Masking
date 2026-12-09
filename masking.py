
import torch

def _box(center, ratio, aspect, height, width):
    if ratio <= 0:
        return None
    area = ratio * height * width                 
    half_h = 0.5 * (area * aspect) ** 0.5         
    half_w = 0.5 * (area / aspect) ** 0.5         
    h, w = int(center[0]), int(center[1])
    top = max(int(round(h - half_h)), 0)
    bottom = min(int(round(h + half_h)), height)
    left = max(int(round(w - half_w)), 0)
    right = min(int(round(w + half_w)), width)
    return top, bottom, left, right

def create_mask(cam, max_coords, min_coords, clean_probability, mu, delta):
    batch_size , height , width = cam.shape
    mask = torch.zeros_like(cam)

    for i in range(batch_size):
        g = float(clean_probability[i])
        regions = (
            (max_coords[i], mu * (1.0 - g)),   
            (min_coords[i], mu * g),          
        )
        for center, ratio in regions:
            aspect = float(torch.empty(()).uniform_(delta, 1.0 / delta))   # Eq. 3
            box = _box(center, ratio, aspect, height, width)
            if box is not None:
                top, bottom, left, right = box
                mask[i, top:bottom, left:right] = 1.0
    return mask



def apply_mask(images, mask):
    mask = mask.unsqueeze(1)
    random_values = torch.empty_like(images).uniform_(0.0, 1.0)
    masked_images = images * (1 - mask) + random_values * mask
    return masked_images
