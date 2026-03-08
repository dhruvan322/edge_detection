import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Edge Detection CVIP Tool",
    page_icon="🖼️",
    layout="wide"
)

st.markdown("<h1 style='text-align:center;'>Edge Detection Techniques for Image Segmentation</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center;'>Sobel, Prewitt, Laplacian and Canny Edge Detection</h4>", unsafe_allow_html=True)

st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.header("Settings")

uploaded_file = st.sidebar.file_uploader(
    "Upload Image",
    type=["jpg","jpeg","png"]
)

method = st.sidebar.selectbox(
    "Select Edge Detection Method",
    ["Sobel","Prewitt","Laplacian","Canny","Compare All"]
)

if method == "Canny":
    threshold1 = st.sidebar.slider("Threshold 1",0,255,100)
    threshold2 = st.sidebar.slider("Threshold 2",0,255,200)

st.sidebar.markdown("---")

# ---------------- SIMPLE EXPLANATIONS ----------------
explanations = {

"Sobel":
"Sobel detects edges by checking how quickly brightness changes in the image. It looks in both horizontal and vertical directions.",

"Prewitt":
"Prewitt is another edge detector that finds edges by measuring brightness changes in the image. It works similar to Sobel but uses a simpler filter.",

"Laplacian":
"Laplacian detects edges by finding areas where brightness changes very quickly. It highlights fine details but can also detect noise.",

"Canny":
"Canny is a more advanced edge detector. It first removes noise and then finds clear and thin edges. It is known for producing accurate edges."
}

# ---------------- PROCESS IMAGE ----------------
if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image_np = np.array(image)

    if len(image_np.shape)==3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_np

    gray = cv2.GaussianBlur(gray,(5,5),0)

    # ---------- EDGE FUNCTIONS ----------
    def sobel_edge():
        sobelx = cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)
        sobely = cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)
        return np.uint8(np.absolute(cv2.magnitude(sobelx,sobely)))

    def prewitt_edge():
        kernelx = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
        kernely = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
        x = cv2.filter2D(gray,-1,kernelx)
        y = cv2.filter2D(gray,-1,kernely)
        return np.uint8(np.absolute(cv2.magnitude(np.float32(x),np.float32(y))))

    def laplacian_edge():
        return np.uint8(np.absolute(cv2.Laplacian(gray,cv2.CV_64F)))

    def canny_edge():
        return cv2.Canny(gray,threshold1,threshold2)

    # ---------- RESULTS ----------
    if method=="Sobel":
        result = sobel_edge()

    elif method=="Prewitt":
        result = prewitt_edge()

    elif method=="Laplacian":
        result = laplacian_edge()

    elif method=="Canny":
        result = canny_edge()

    else:
        result = None

    # ---------------- EDGE DETECTION SECTION ----------------
    if method!="Compare All":

        st.header("Edge Detection")

        st.info(explanations[method])

        col1,col2 = st.columns(2)

        with col1:
            st.image(image,caption="Original Image",use_container_width=True)

        with col2:
            st.image(result,caption=f"{method} Edge Detection",use_container_width=True)

        # Download button
        result_image = Image.fromarray(result)
        buf = io.BytesIO()
        result_image.save(buf,format="PNG")

        st.download_button(
            label="Download Result Image",
            data=buf.getvalue(),
            file_name="edge_result.png",
            mime="image/png"
        )

    # ---------------- HISTOGRAM SECTION ----------------
    st.header("Histogram Analysis")

    st.write("A histogram shows how brightness values are distributed in an image. It helps us understand how dark or bright the image is.")

    if method!="Compare All":

        col1,col2 = st.columns(2)

        with col1:
            st.write("Original Image Histogram")
            fig1,ax1 = plt.subplots()
            ax1.hist(gray.ravel(),256,[0,256])
            st.pyplot(fig1)

        with col2:
            st.write(f"{method} Image Histogram")
            fig2,ax2 = plt.subplots()
            ax2.hist(result.ravel(),256,[0,256])
            st.pyplot(fig2)

    else:

        sobel = sobel_edge()
        prewitt = prewitt_edge()
        laplacian = laplacian_edge()
        canny = cv2.Canny(gray,100,200)

        col1,col2 = st.columns(2)

        with col1:
            st.write("Sobel Histogram")
            fig1,ax1 = plt.subplots()
            ax1.hist(sobel.ravel(),256,[0,256])
            st.pyplot(fig1)

        with col2:
            st.write("Prewitt Histogram")
            fig2,ax2 = plt.subplots()
            ax2.hist(prewitt.ravel(),256,[0,256])
            st.pyplot(fig2)

        col3,col4 = st.columns(2)

        with col3:
            st.write("Laplacian Histogram")
            fig3,ax3 = plt.subplots()
            ax3.hist(laplacian.ravel(),256,[0,256])
            st.pyplot(fig3)

        with col4:
            st.write("Canny Histogram")
            fig4,ax4 = plt.subplots()
            ax4.hist(canny.ravel(),256,[0,256])
            st.pyplot(fig4)

    # ---------------- ALGORITHM COMPARISON ----------------
    if method=="Compare All":

        st.header("Algorithm Comparison")

        sobel = sobel_edge()
        prewitt = prewitt_edge()
        laplacian = laplacian_edge()
        canny = cv2.Canny(gray,100,200)

        col1,col2 = st.columns(2)

        with col1:
            st.image(sobel,caption="Sobel",use_container_width=True)

        with col2:
            st.image(prewitt,caption="Prewitt",use_container_width=True)

        col3,col4 = st.columns(2)

        with col3:
            st.image(laplacian,caption="Laplacian",use_container_width=True)

        with col4:
            st.image(canny,caption="Canny",use_container_width=True)

else:
    st.warning("Please upload an image.")

st.divider()

st.markdown("""
<center>
CVIP Project – Edge Detection for Image Segmentation  
Developed using Streamlit and OpenCV
</center>
""",unsafe_allow_html=True)