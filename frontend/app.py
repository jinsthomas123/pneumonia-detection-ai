import streamlit as st
import requests
import base64
from PIL import Image
import io

st.set_page_config(page_title="Pneumonia Detection AI", layout="centered")

st.title("🫁 Pneumonia Detection from Chest X-Ray")
st.write("Upload a chest X-ray image to detect infection areas highlighted in red.")

uploaded_file = st.file_uploader("Choose a Chest X-Ray Image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded X-Ray", use_container_width=True)
    
    if st.button("Analyze Image"):
        with st.spinner("Analyzing image..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = requests.post("http://127.0.0.1:8000/predict", files=files)
                
                if response.status_code == 200:
                    data = response.json()
                    prediction = data.get("prediction", "Unknown")
                    raw_confidence = data.get("confidence", 0)
                    img_b64 = data.get("image_base64", None)

                    # Safe confidence conversion
                    val = float(raw_confidence.replace("%", "").strip()) if isinstance(raw_confidence, str) else float(raw_confidence)
                    confidence_val = val / 100.0 if val > 1.0 else val

                    st.markdown("---")
                    st.subheader("Analysis Result")
                    
                    if prediction.lower() == "pneumonia":
                        st.error(f"**Prediction:** {prediction} Detected")
                    else:
                        st.success(f"**Prediction:** {prediction}")
                        
                    st.info(f"**Confidence Score:** {confidence_val * 100:.2f}%")

                    # Display image with red bounding boxes/highlights
                    if img_b64:
                        st.subheader("Visual Detection Map (Highlighted Regions)")
                        img_bytes = base64.b64decode(img_b64)
                        annotated_image = Image.open(io.BytesIO(img_bytes))
                        st.image(annotated_image, caption="Red boxes highlight suspected infection zones", use_container_width=True)
                        
                else:
                    st.error("Server error processing image.")
            except Exception as e:
                st.error(f"Error: {str(e)}")