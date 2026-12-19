import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="StyleLens", page_icon="✦", layout="wide")
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;700&display=swap');
.stApp {background:#F8F5F0;}
[data-testid="stHeader"] {background:#F8F5F0;}
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {direction:rtl;text-align:right;font-family:Tajawal,Arial,sans-serif;}
[data-testid="stMarkdownContainer"] h1 {color:#784653;}
</style>
""")
st.title("✦ StyleLens")
st.caption("دولابك الرقمي ومختبر معالجة الصور")

# 1. Common image functions
def read_image(upload):
    data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is not None:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return None

def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def dominant_color(image):
    # Resize, crop, blur, then group similar colors using K-means.
    small = cv2.resize(image, (150, 150))
    crop = small[20:130, 20:130]
    blurred = cv2.GaussianBlur(crop, (5, 5), 0)
    pixels = np.float32(blurred.reshape(-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, labels, centers = cv2.kmeans(pixels, 4, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=4)
    r, g, b = np.uint8(np.round(centers[np.argmax(counts)]))
    return f"#{r:02X}{g:02X}{b:02X}"

def download_image(image):
    # Convert RGB back to BGR before saving with OpenCV.
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", image)
    if ok:
        st.download_button("تحميل الصورة الناتجة", buffer.tobytes(),
                           file_name="processed.png", mime="image/png")

# 2. Store wardrobe items during the session
if "lite_items" not in st.session_state:
    st.session_state.lite_items = []

def wardrobe():
    st.header("دولابي الرقمي")
    left, right = st.columns(2)
    with left:
        name = st.text_input("اسم قطعة الملابس")
        category = st.selectbox("نوع القطعة", ["قميص", "بنطلون", "فستان", "حجاب", "أخرى"])
        method = st.radio("تحديد اللون", ["يدوي", "من صورة"], horizontal=True)
        color = None
        if method == "يدوي":
            color = st.color_picker("اختاري اللون", "#784653")
        else:
            upload = st.file_uploader("ارفعي صورة الملابس", type=["jpg", "jpeg", "png"])
            if upload is not None:
                image = read_image(upload)
                if image is None:
                    st.error("تعذر قراءة الصورة.")
                else:
                    st.image(image, width=240)
                    color = dominant_color(image)
                    st.success(f"اللون الغالب: {color}")
                    color = st.color_picker("راجعي اللون المستخرج", color, key="detected"+color)
        if st.button("إضافة القطعة", type="primary"):
            if name.strip() and color:
                st.session_state.lite_items.append((name.strip(), category, color))
                st.success("تمت الإضافة.")
            else:
                st.warning("اكتبي الاسم وحددي اللون أولًا.")
    with right:
        items = st.session_state.lite_items
        st.subheader(f"القطع المضافة: {len(items)}")
        if not items:
            st.info("الدولاب فارغ.")
        for i, (name, category, color) in enumerate(items):
            a, b = st.columns([4, 1])
            with a:
                st.write(name, "—", category)
                st.html(f'<div style="background:{color};height:35px;border:1px solid #D8CABE;border-radius:8px"></div>')
                st.caption(color)
            if b.button("حذف", key=f"delete_{i}"):
                items.pop(i)
                st.rerun()
        if items and st.button("مسح الدولاب بالكامل"):
            items.clear()
            st.rerun()
        st.caption("تُحفظ القطع أثناء الجلسة فقط.")

# 3. Interactive image processing lab
def image_lab():
    st.header("مختبر معالجة الصور")
    upload = st.file_uploader("ارفعي صورة للتجربة", type=["jpg", "jpeg", "png"], key="lab")
    if upload is None:
        st.info("ارفعي صورة أولًا.")
        return
    image = read_image(upload)
    if image is None:
        st.error("تعذر قراءة الصورة.")
        return
    h, w = image.shape[:2]
    operation = st.selectbox("اختاري العملية", ["Grayscale", "Flip", "Crop", "Resize",
                             "Blur", "Canny", "Dilate", "Erode", "Translation"])
    # Each operation uses the original RGB image.
    if operation == "Grayscale":
        result = grayscale(image)

    elif operation == "Flip":
        direction = st.radio("الاتجاه", ["أفقي", "رأسي", "الاتجاهان"], horizontal=True)
        code = {"أفقي": 1, "رأسي": 0, "الاتجاهان": -1}[direction]
        result = cv2.flip(image, code)

    elif operation == "Crop":
        x1, x2 = st.slider("العرض (%)", 0, 100, (15, 85))
        y1, y2 = st.slider("الارتفاع (%)", 0, 100, (15, 85))
        x = min(w-1, w*x1//100)
        y = min(h-1, h*y1//100)
        result = image[y:max(y+1, h*y2//100), x:max(x+1, w*x2//100)]

    elif operation == "Resize":
        new_w = st.number_input("العرض الجديد", 1, 1600, min(w, 400))
        new_h = st.number_input("الارتفاع الجديد", 1, 1600, min(h, 400))
        result = cv2.resize(image, (new_w, new_h))

    elif operation == "Blur":
        k = st.select_slider("حجم الـ Kernel", options=[3, 5, 7, 9, 15, 21], value=5)
        result = cv2.GaussianBlur(image, (k, k), 0)

    elif operation == "Canny":
        low, high = st.slider("حدود اكتشاف الحواف", 0, 255, (50, 150))
        blurred = cv2.GaussianBlur(grayscale(image), (5, 5), 0)
        result = cv2.Canny(blurred, low, high)

    elif operation in ["Dilate", "Erode"]:
        threshold = st.slider("عتبة القناع الثنائي", 0, 255, 128)
        _, mask = cv2.threshold(grayscale(image), threshold, 255, cv2.THRESH_BINARY)
        if st.checkbox("عكس الأبيض والأسود"):
            mask = cv2.bitwise_not(mask)
        k = st.select_slider("حجم الـ Kernel", options=[3, 5, 7, 9], value=3)
        kernel = np.ones((k, k), np.uint8)
        if operation == "Dilate":
            result = cv2.dilate(mask, kernel, iterations=1)
        else:
            result = cv2.erode(mask, kernel, iterations=1)

    else:  # Translation
        dx = st.slider("الإزاحة الأفقية X", -w, w, w//5)
        dy = st.slider("الإزاحة الرأسية Y", -h, h, h//5)
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        result = cv2.warpAffine(image, matrix, (w, h))

    # 4. Show original and processed images side by side
    a, b = st.columns(2)
    a.image(image, caption=f"Original | {w} × {h}", width="stretch")
    rh, rw = result.shape[:2]
    b.image(result, caption=f"{operation} | {rw} × {rh}", width="stretch")
    if operation in ["Dilate", "Erode"]:
        with st.expander("القناع الثنائي قبل المعالجة"):
            st.image(mask, width=300)
    download_image(result)

# 5. Navigation
page = st.radio("القسم", ["Digital Wardrobe · دولابي", "Image Processing Lab · مختبر الصور"],
                horizontal=True, label_visibility="collapsed")
st.divider()
if page.startswith("Digital"):
    wardrobe()
else:
    image_lab()
