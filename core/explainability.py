import cv2
import numpy as np
import os

def generate_heatmap(image_path, output_path="heatmap_result.jpg"):
    print(f"[*] Generating Explainable AI (XAI) Heatmap for {image_path}...")
    try:
        # Load the original image
        img = cv2.imread(image_path)
        if img is None:
            print("[-] Error: Could not read image.")
            return False
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calculate spatial anomalies (high-frequency edges often indicate manipulation)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian = np.abs(laplacian)
        
        # Normalize the variance into a 0-255 scale for color mapping
        heatmap = cv2.normalize(laplacian, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Apply the classic JET color map (Red = High Anomaly, Blue = Low Anomaly)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Overlay the heatmap onto the original image (60% original, 40% heatmap)
        superimposed_img = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
        
        # Save the result
        cv2.imwrite(output_path, superimposed_img)
        print(f"[+] XAI Heatmap generated successfully -> Saved as {output_path}")
        return True
        
    except Exception as e:
        print(f"[-] Heatmap generation failed: {e}")
        return False

if __name__ == "__main__":
    print("XAI Heatmap module initialized. Ready to highlight anomalies.")