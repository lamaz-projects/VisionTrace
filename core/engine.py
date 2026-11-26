import os
from core.metadata import analyze_metadata
from core.ela import generate_ela
from core.model_inference import load_model, analyze_authenticity
from core.explainability import generate_heatmap

def process_image(image_path):
    print(f"\n[*] Starting full forensic analysis on: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"[-] Error: Image {image_path} not found.")
        return {"error": "Image not found"}

    # 1. Metadata Analysis
    metadata_results = analyze_metadata(image_path)
    
    # 2. Error Level Analysis (ELA)
    ela_output = "ela_result.jpg"
    ela_success = generate_ela(image_path, ela_output)
    
    # 3. AI Model Inference
    model = load_model()
    ai_results = analyze_authenticity(image_path, model)
    
    # 4. Explainable AI (XAI) Heatmap
    heatmap_output = "heatmap_result.jpg"
    heatmap_success = generate_heatmap(image_path, heatmap_output)
    
    # Combine all results into one unified report
    final_report = {
        "metadata_audit": metadata_results,
        "ela_generated": ela_success,
        "ai_analysis": ai_results,
        "xai_heatmap_generated": heatmap_success,
        "overall_status": "Complete"
    }
    
    print("\n[+] Full forensic pipeline execution successful.")
    return final_report

if __name__ == "__main__":
    print("Core Forensics Engine unified and ready to process incoming API requests.")