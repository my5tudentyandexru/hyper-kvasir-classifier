"""Инференс: предсказание топ-5 классов для одного изображения."""

import torch
import torch.nn.functional as F

def predict_image(image, model, class_names, transform, device):
    """Вернуть {class_name: probability} топ-5 для PIL.Image."""
    if image is None:
        return {}

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)[0]

    results = [(class_names[i], float(probs[i])) for i in range(len(class_names))]
    results.sort(key=lambda x: x[1], reverse=True)
    return {name: prob for name, prob in results[:5]}