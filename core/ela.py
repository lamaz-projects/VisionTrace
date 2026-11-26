import cv2
import numpy as np
import os

def generate_ela(image_path, output_path="ela_result.jpg", quality=90):
    print(f"[*] Generating Error Level Analysis (ELA) for {image_path}...")
    try:
        # Read the original image
        original = cv2.imread(image_path)
        if original is None:
            print("[-] Error: Could not read image.")
            return False

        # Save a temporary compressed version
        temp_path = "temp_ela.jpg"
        cv2.imwrite(temp_path, original, [cv2.IMWRITE_JPEG_QUALITY, quality])

        # Read the temporary compressed image back in
        compressed = cv2.imread(temp_path)

        # Calculate the absolute difference between the two images
        diff = cv2.absdiff(original, compressed)

        # Enhance the difference so it is visible to the human eye
        # Find the maximum difference pixel value to calculate the scale
        extrema = cv2.minMaxLoc(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY))
        max_diff = extrema[1]
        
        # Avoid division by zero if images are identical
        if max_diff == 0:
            max_diff = 1 
            
        scale = 255.0 / max_diff
        ela_image = cv2.convertScaleAbs(diff, alpha=scale)

        # Save the resulting ELA heatmap
        cv2.imwrite(output_path, ela_image)
        
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        print(f"[+] ELA generated successfully -> Saved as {output_path}")
        return True

    except Exception as e:
        print(f"[-] ELA processing failed: {e}")
        return False

if __name__ == "__main__":
    print("ELA module initialized. Ready to process images.")