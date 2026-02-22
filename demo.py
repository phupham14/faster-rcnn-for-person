import streamlit as st
import torch
import torchvision
import numpy as np
import cv2
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models import ResNet50_Weights

# -----------------------
# Load model
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    anchor_generator = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=((0.2, 0.3, 0.5, 1.0), (0.2, 0.3, 0.5, 1.0), (0.2, 0.3, 0.5, 1.0), (0.2, 0.3, 0.5, 1.0), (0.2, 0.3, 0.5, 1.0),)
    )
    weights_backbone = ResNet50_Weights.DEFAULT

    model = fasterrcnn_resnet50_fpn(
      weights=None,                # không load full COCO
      weights_backbone=weights_backbone,  # chỉ backbone pretrained
      rpn_anchor_generator=anchor_generator,
      num_classes=2                # background + person
    )

    model.load_state_dict(
        torch.load("fasterrcnn_inria_best.pth", map_location=device)
    )
    model.to(device)
    model.eval()
    return model

model = load_model()

# -----------------------
# UI
# -----------------------
st.title("👤 Person Detection - Faster R-CNN (INRIA)")
st.write("Upload an image to detect **persons**")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

score_threshold = st.slider(
    "Confidence threshold",
    0.1, 0.9, 0.5, 0.05
)

# -----------------------
# Inference
# -----------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")


    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor()
    ])

    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        img_tensor = transform(image).unsqueeze(0).to(device)
        outputs = model(img_tensor)[0]

    for key, val in outputs[0].items():
        print(key, type(val), val.shape if isinstance(val, torch.Tensor) else val)

# Chuyển về CPU để vẽ
    boxes = outputs["boxes"].detach().cpu().numpy()
    scores = outputs["scores"].detach().cpu().numpy()

    img_np = np.array(image).copy()
    count = 0
    for box, score in zip(boxes, scores):
        if score < score_threshold:
            continue

        count += 1
        x1, y1, x2, y2 = map(int, box)

        cv2.rectangle(img_np, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(
            img_np, f"Person {score:.2f}",
            (x1, y1-5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2
        )

    st.success(f"Detected persons: {count}")
    st.image(img_np, channels="RGB", width=700)  # 700 pixels chiều ngang
