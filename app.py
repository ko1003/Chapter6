
import streamlit as st
import torch
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Food Recognition",
    page_icon="🍔",
    layout="centered"
)

# -----------------------------
# Load EfficientNet-B0
# -----------------------------
@st.cache_resource
def load_model():

    weights = EfficientNet_B0_Weights.DEFAULT

    model = efficientnet_b0(weights=weights)

    model.eval()

    preprocess = weights.transforms()

    categories = weights.meta["categories"]

    return model, preprocess, categories


# -----------------------------
# Prediction Function
# -----------------------------
def predict_image(image, model, preprocess, categories):

    image = image.convert("RGB")

    input_tensor = preprocess(image)

    input_batch = input_tensor.unsqueeze(0)

    with torch.no_grad():

        output = model(input_batch)

        probabilities = torch.nn.functional.softmax(
            output[0], dim=0
        )

    top5_prob, top5_catid = torch.topk(
        probabilities, 5
    )

    results = []

    for score, category_id in zip(
        top5_prob, top5_catid
    ):

        results.append({
            "food": categories[category_id.item()],
            "confidence": score.item() * 100
        })

    return results


# -----------------------------
# Main Website
# -----------------------------
st.title("🍔 AI Food Recognition")

st.subheader(
    "ระบบจำแนกประเภทอาหารด้วย EfficientNet-B0"
)

st.write(
    "อัปโหลดรูปภาพเพื่อให้ AI วิเคราะห์และจำแนกประเภทภาพ"
)

st.divider()

uploaded_file = st.file_uploader(
    "เลือกรูปภาพอาหาร",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="รูปภาพที่อัปโหลด",
        use_container_width=True
    )

    if st.button("🔍 วิเคราะห์รูปภาพ", type="primary"):

        with st.spinner("AI กำลังวิเคราะห์รูปภาพ..."):

            try:

                model, preprocess, categories = load_model()

                results = predict_image(
                    image,
                    model,
                    preprocess,
                    categories
                )

                st.success("วิเคราะห์รูปภาพสำเร็จ!")

                st.subheader("📊 ผลการทำนาย")

                best_result = results[0]

                st.metric(
                    label="ผลการทำนายอันดับ 1",
                    value=best_result["food"],
                    delta=f'{best_result["confidence"]:.2f}% Confidence'
                )

                st.subheader("ผลการทำนาย 5 อันดับแรก")

                for index, result in enumerate(results):

                    st.write(
                        f'{index + 1}. {result["food"]}'
                    )

                    st.progress(
                        result["confidence"] / 100
                    )

                    st.caption(
                        f'Confidence: {result["confidence"]:.2f}%'
                    )

            except Exception as error:

                st.error(f"เกิดข้อผิดพลาด: {error}")

st.divider()

st.caption(
    "Developed with Python, PyTorch and EfficientNet-B0"
)
