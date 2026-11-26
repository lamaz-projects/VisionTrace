import torch
import torchvision.models as models
import os

os.makedirs('models', exist_ok=True)

print("Downloading baseline ResNet50 model weights...")
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

torch.save(model.state_dict(), 'models/baseline_resnet50.pth')
print("Model saved to models/baseline_resnet50.pth")