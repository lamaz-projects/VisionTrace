from PIL import Image
from PIL.ExifTags import TAGS

def analyze_metadata(image_path):
    print(f"[*] Scanning {image_path} for EXIF metadata...")
    try:
        image = Image.open(image_path)
        # Extract raw EXIF data
        exif_data = image.getexif()
        
        if not exif_data:
            print("[!] ALERT: No EXIF data found. Metadata may have been intentionally stripped.")
            return {"status": "Missing", "suspicious": True, "data": {}}
            
        clean_metadata = {}
        for tag_id, value in exif_data.items():
            tag = TAGS.get(tag_id, tag_id)
            # Skip massive binary data blocks for cleaner output
            if isinstance(value, bytes):
                continue
            clean_metadata[tag] = str(value)
            
        # Flag known manipulation software
        software = clean_metadata.get("Software", "Unknown")
        is_suspicious = "Photoshop" in software or "GIMP" in software
        
        if is_suspicious:
            print(f"[!] WARNING: Editing software signature detected -> {software}")
        else:
            print(f"[+] Source software trace -> {software}")
            
        return {
            "status": "Found",
            "suspicious": is_suspicious,
            "data": clean_metadata
        }
        
    except Exception as e:
        print(f"[-] Error reading image: {e}")
        return {"status": "Error", "suspicious": False, "data": {}}

if __name__ == "__main__":
    print("Metadata extraction module initialized and ready for use.")