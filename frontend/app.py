import os
import requests
import streamlit as st

# Routes to Docker service 'backend' inside containers, or 'localhost' on Windows host
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="VisionTrace - AI Forensics Lab", layout="wide")
st.title("🔍 VisionTrace - AI Media Forensics Lab")
st.markdown("Upload an image to perform Error Level Analysis (ELA), EXIF metadata extraction, and AI forgery detection.")

uploaded_file = st.file_uploader("Upload an image (JPG, JPEG, PNG)...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Image")
        st.image(uploaded_file, use_container_width=True)

    if st.button("Run Forensics Analysis", type="primary"):
        files = {
            "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
        }
        
        with st.spinner("Processing image through VisionTrace forensics pipeline..."):
            try:
                response = requests.post(f"{BACKEND_URL}/analyze", files=files, timeout=60)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    with col2:
                        st.subheader("Analysis Results")
                        score = data.get("forgery_score", 0.0)
                        st.metric("Forgery Probability", f"{score * 100:.1f}%")
                        
                        if score > 0.5:
                            st.error("⚠️ High risk of digital manipulation detected!")
                        else:
                            st.success("✅ Image structure and metadata appear authentic.")
                    
                    st.divider()
                    
                    tab1, tab2, tab3 = st.tabs(["Error Level Analysis (ELA)", "Grad-CAM Heatmap", "EXIF Metadata"])
                    
                    with tab1:
                        if data.get("ela_image"):
                            st.image(data["ela_image"], caption="ELA Compression Error Map", use_container_width=True)
                        else:
                            st.info("No ELA output generated.")
                            
                    with tab2:
                        if data.get("heatmap_image"):
                            st.image(data["heatmap_image"], caption="Grad-CAM AI Attention Visualizer", use_container_width=True)
                        else:
                            st.info("No Grad-CAM heatmap generated.")
                            
                    with tab3:
                        if data.get("metadata"):
                            st.json(data["metadata"])
                        else:
                            st.info("No technical EXIF metadata found in image header.")
                            
                else:
                    st.error(f"Backend API Error ({response.status_code}): {response.text}")
                    
            except requests.exceptions.RequestException as e:
                st.error(f"Failed to reach backend API at `{BACKEND_URL}`.\n\nError details: {e}")