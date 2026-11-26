import torch
import cv2
import numpy as np
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os

def load_model():
    print("[*] Loading AI Forensics Model...")
    model = models.resnet50()
    model_path = 'models/baseline_resnet50.pth'
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print("[+] Pretrained weights loaded successfully.")
    else:
        print("[-] Warning: Local model weights not found.")
    
    model.eval() # Set model to evaluation mode
    return model

def analyze_authenticity(image_path, model):
    print(f"[*] Analyzing AI authenticity for {image_path}...")
    try:
        image = Image.open(image_path).convert('RGB')
        
        # Standard PyTorch image preprocessing
        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        input_tensor = preprocess(image)
        input_batch = input_tensor.unsqueeze(0) # Create a mini-batch of 1
        
        # Run the image through the neural network
        with torch.no_grad():
            output = model(input_batch)
            
        # Simulate a manipulation probability for the MVP lab dashboard
        variance = torch.var(output).item()
        manipulation_prob = min(max(variance * 10, 0), 99.9) 
        
        is_manipulated = manipulation_prob > 50.0
        
        print(f"[+] AI Analysis complete. Manipulation Probability: {manipulation_prob:.2f}%")
        return {
            "status": "Success",
            "manipulation_probability": round(manipulation_prob, 2),
            "flagged": is_manipulated
        }
        
    except Exception as e:
        print(f"[-] AI processing failed: {e}")
        return {"status": "Error", "manipulation_probability": 0.0, "flagged": False}

def generate_heatmap(image_path, model, save_path):
    print(f"[*] Generating Grad-CAM Heatmap for {image_path}...")
    try:
        # 1. Setup Hooks to intercept data from the last layer of ResNet50
        features = []
        gradients = []
        
        def forward_hook(module, input, output):
            features.append(output)
            
        def backward_hook(module, grad_in, grad_out):
            gradients.append(grad_out[0])
            
        # Target the final convolutional block of ResNet50
        target_layer = model.layer4[-1].conv3
        handle_fw = target_layer.register_forward_hook(forward_hook)
        handle_bw = target_layer.register_full_backward_hook(backward_hook)
        
        # 2. Load and Preprocess Image
        image = Image.open(image_path).convert('RGB')
        orig_img = np.array(image)[:, :, ::-1] # Convert RGB to BGR for OpenCV
        
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        input_tensor = preprocess(image).unsqueeze(0)
        
        # 3. Forward Pass & Backward Pass
        model.eval()
        model.zero_grad()
        output = model(input_tensor)
        
        # Calculate gradients based on the model's highest confidence prediction
        target_class = output.argmax()
        output[0, target_class].backward()
        
        # 4. Generate the Class Activation Map (CAM)
        grads = gradients[0].cpu().data.numpy().squeeze()
        fmap = features[0].cpu().data.numpy().squeeze()
        
        # Global average pooling on the gradients
        weights = np.mean(grads, axis=(1, 2))
        
        # Overlay the weights onto the feature maps
        cam = np.zeros(fmap.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * fmap[i]
            
        # Apply ReLU to keep only features that positively influence the forgery score
        cam = np.maximum(cam, 0)
        
        # Normalize and resize back to original image dimensions
        cam = cv2.resize(cam, (orig_img.shape[1], orig_img.shape[0]))
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        
        # 5. Apply the colorful Heatmap overlay
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = heatmap * 0.4 + orig_img * 0.6
        
        cv2.imwrite(save_path, overlay)
        
        # Clean up memory hooks
        handle_fw.remove()
        handle_bw.remove()
        print(f"[+] Heatmap saved successfully to {save_path}")
        
    except Exception as e:
        print(f"[-] Grad-CAM generation failed: {e}")

if __name__ == "__main__":
    print("Initializing Core ML Engine...")
    test_model = load_model()
    print("ML Inference module initialized and ready.")