import os
import sys
import base64
import uuid
import shutil
from fastapi import FastAPI, File, UploadFile

# Ensure Python reads the root directory properly inside Docker
sys.path.append("/app")

# Direct imports using your exact file and function names
from core.metadata import analyze_metadata
from core.ela import generate_ela
from core.model_inference import load_model, analyze_authenticity, generate_heatmap
app = FastAPI(title="VisionTrace Backend")

# Initialize the PyTorch model globally once when the API starts
print("[*] Initializing AI Model globally...")
ai_model = load_model()

def get_base64_image(filepath: str):
    """Converts saved images to Base64 strings for Streamlit rendering."""
    if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
        with open(filepath, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded_string}"
    return None

@app.post("/analyze")
async def analyze_image_endpoint(file: UploadFile = File(...)):
    print(f"\n[*] API received file for analysis: {file.filename}")
    
    os.makedirs("temp_uploads", exist_ok=True)
    session_id = str(uuid.uuid4())[:8]
    safe_filename = file.filename.replace(" ", "_")
    file_path = f"temp_uploads/{session_id}_{safe_filename}"
    
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # 1. EXIF Metadata Extraction
    try:
        # Extract the 'data' dictionary from your custom return format
        metadata_response = analyze_metadata(file_path)
        exif_data = metadata_response.get("data", {})
    except Exception as e:
        exif_data = {"Error": str(e)}

    # 2. Error Level Analysis (ELA)
    ela_output_path = f"ela_{session_id}.jpg"
    if os.path.exists("ela_result.jpg"): os.remove("ela_result.jpg")
    
    try:
        generate_ela(file_path, save_path=ela_output_path)
    except TypeError:
        generate_ela(file_path)
        if os.path.exists("ela_result.jpg"):
            shutil.move("ela_result.jpg", ela_output_path)

    # 3. AI Authenticity Inference
    try:
        ai_response = analyze_authenticity(file_path, ai_model)
        # Convert your 0-100 score back to 0.0-1.0 so Streamlit's (score * 100) displays correctly
        raw_score = ai_response.get("manipulation_probability", 0.0)
        probability_score = raw_score / 100.0
    except Exception:
        probability_score = 0.0

# 4. Grad-CAM Heatmap Generation
    heatmap_output_path = f"heatmap_{session_id}.jpg"
    generate_heatmap(file_path, ai_model, save_path=heatmap_output_path)

    return {
        "forgery_score": float(probability_score),
        "metadata": exif_data,
        "ela_image": get_base64_image(ela_output_path),
        "heatmap_image": get_base64_image(heatmap_output_path)
    }