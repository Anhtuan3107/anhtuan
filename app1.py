#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phiên bản sửa hoàn chỉnh: 'app_yolo_improved.py'
Mục tiêu: cải thiện độ chính xác suy luận (tối ưu inference) — tận dụng
- chuyển model sang thiết bị đúng (GPU nếu có), dùng half precision khi phù hợp
- bật augmentation ở inference (TTA) bằng tham số `augment=True`
- làm sạch/tiền xử lý ảnh (CLAHE trên kênh V) để cải thiện tương phản
- fuse model khi có thể, và cache model để tránh tải lại nhiều lần
- cho phép tùy chỉnh nhanh các tham số inference từ giao diện

LƯU Ý QUAN TRỌNG:
- Không có thay đổi phần client/UI sẽ "bảo đảm 90%" chính xác nếu model chưa được huấn luyện tốt cho dữ liệu của bạn. Các thay đổi sau tăng cơ hội tốt hơn bằng cách sử dụng TTA, tiền xử lý và GPU, nhưng kết quả cuối cùng còn phụ thuộc vào chất lượng weights, dữ liệu huấn luyện, và nhãn.
- Nếu bạn muốn thực sự đạt >90% chính xác, hãy cân nhắc: fine-tune model trên dataset của bạn (annotation chính xác, đủ mẫu), sử dụng augmentation khi train, kiểm tra validation set, và điều chỉnh threshold/class weights.

Cài đặt:
    pip install -U ultralytics gradio opencv-python numpy
Chạy:
    python app_yolo_improved.py

"""

import os
import sys
from typing import List, Dict, Optional, Tuple
from collections import Counter

import gradio as gr

# ===== YOLO / Torch / OpenCV / NumPy =====
try:
    from ultralytics import YOLO
except Exception as e:
    raise SystemExit("Chưa cài 'ultralytics'. Hãy chạy: pip install -U ultralytics. Chi tiết: " + str(e))

try:
    import torch
except Exception as e:
    raise SystemExit("Chưa cài 'torch'. Hãy cài đúng bản GPU/CPU theo máy bạn. Chi tiết: " + str(e))

try:
    import cv2
except Exception as e:
    raise SystemExit("Chưa cài 'opencv-python'. Chạy: pip install opencv-python. Chi tiết: " + str(e))

try:
    import numpy as np
except Exception as e:
    raise SystemExit("Chưa cài 'numpy'. Chạy: pip install numpy. Chi tiết: " + str(e))

# ================== BỘ NHỚ CACHE MODEL ==================
CURRENT_MODEL: Optional[YOLO] = None
CURRENT_WEIGHTS: Optional[str] = None
CURRENT_DEVICE: Optional[str] = None
CURRENT_HALF: bool = False


# ================ HỖ TRỢ TIỀN XỬ LÝ ẢNH ================

def enhance_contrast_clahe_bgr(bgr: np.ndarray) -> np.ndarray:
    """Áp dụng CLAHE nhẹ trên kênh V (HSV) để tăng tương phản cho ảnh màu.
    Giúp model dễ nhận diện hơn trong nhiều trường hợp ánh sáng xấu.
    """
    try:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        v2 = clahe.apply(v)
        hsv2 = cv2.merge([h, s, v2])
        bgr2 = cv2.cvtColor(hsv2, cv2.COLOR_HSV2BGR)
        return bgr2
    except Exception:
        return bgr


# ================== TẢI MODEL (CẢI TIẾN) ==================

def load_model(weights_path: str, device: str, force_half: bool = True) -> YOLO:
    """Tải model YOLO và cache theo (weights, device). Cố gắng:
    - đưa model sang device đúng (cpu/gpu)
    - fuse layers nếu có (tăng tốc inference)
    - dùng half precision khi phù hợp (GPU + CUDA hỗ trợ)
    """
    global CURRENT_MODEL, CURRENT_WEIGHTS, CURRENT_DEVICE, CURRENT_HALF

    if not weights_path:
        raise ValueError("Bạn chưa nhập/chọn trọng số (best.pt).")

    # Reuse cache nếu trùng
    if (
        CURRENT_MODEL is not None
        and weights_path == CURRENT_WEIGHTS
        and device == CURRENT_DEVICE
    ):
        return CURRENT_MODEL

    # Lấy device thực sự
    use_device = device
    if isinstance(device, str):
        dev_low = device.lower()
        if dev_low != "cpu":
            if torch.cuda.is_available():
                # user có thể truyền '0' hoặc 'cuda:0'
                if dev_low.isnumeric():
                    use_device = f"cuda:{dev_low}"
                else:
                    use_device = device
            else:
                use_device = "cpu"

    try:
        model = YOLO(weights_path)
    except Exception as e:
        raise RuntimeError(f"Không tải được model từ '{weights_path}'. Kiểm tra đường dẫn/tên file. Chi tiết: {e}")

    # Chuyển device
    try:
        model.to(use_device)
    except Exception:
        pass

    # Fuse (tăng tốc, giảm một vài lỗi nhỏ khi inference)
    try:
        model.fuse()
    except Exception:
        # Một vài phiên bản ultralytics không expose fuse(), bỏ qua nếu lỗi
        pass

    # Half precision nếu có GPU
    half = False
    if force_half and 'cuda' in str(use_device).lower() and torch.cuda.is_available():
        try:
            model.model.half()  # nếu backend cho phép
            half = True
        except Exception:
            half = False

    CURRENT_MODEL = model
    CURRENT_WEIGHTS = weights_path
    CURRENT_DEVICE = use_device
    CURRENT_HALF = half
    return model


# ================== ĐỂ HIỂN THỊ KẾT QUẢ DẠNG BẢNG ================

def parse_custom_names(text: str) -> Optional[Dict[int, str]]:
    if not text:
        return None
    parts = [p.strip() for p in text.split(',') if p.strip()]
    if not parts:
        return None
    return {i: n for i, n in enumerate(parts)}


def _result_to_table(res, image_name: str, names_map: Optional[Dict[int, str]] = None):
    rows = []
    if names_map is None:
        names_src = getattr(res, 'names', None)
        if isinstance(names_src, dict):
            names_map = names_src
        elif isinstance(names_src, (list, tuple)):
            names_map = {i: str(n) for i, n in enumerate(names_src)}
        else:
            names_map = {}

    boxes = getattr(res, 'boxes', None)
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls  = boxes.cls.cpu().numpy().astype(int)
        for i in range(len(cls)):
            x1, y1, x2, y2 = xyxy[i].tolist()
            label_name = names_map.get(int(cls[i]), str(int(cls[i])))
            rows.append({
                "ảnh": os.path.basename(image_name),
                "lớp": label_name,
                "độ tin cậy": float(conf[i]),
                "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
            })
    return rows


def _counts_for_image(res, image_name: str, names_map: Dict[int, str]):
    rows = []
    boxes = getattr(res, 'boxes', None)
    if boxes is None or len(boxes) == 0:
        return rows
    cls = boxes.cls.cpu().numpy().astype(int)
    counter = Counter(cls)
    for cid, c in counter.items():
        rows.append({
            "ảnh": os.path.basename(image_name),
            "lớp": names_map.get(int(cid), str(int(cid))),
            "số lượng": int(c),
        })
    return rows


def _to_table_list(rows, columns):
    out = []
    for r in rows:
        out.append([r.get(col, None) for col in columns])
    return out


# ================== HÀM SUY LUẬN CHÍNH (NÂNG CAO) ==================

def predict_images(
    weights_path: str,
    device: str,
    weights_file,
    custom_names_text: str,
    images: List[gr.File],
    conf: float,
    iou: float,
    imgsz: int,
    max_det: int,
    save_outputs: bool,
    out_dir: str,
    use_clahe: bool = True,
    tta: bool = True,
    force_half: bool = True,
) -> Tuple[list, list, list, list, str, str]:
    """Nhận ảnh, chạy YOLO với 1 vài tối ưu nhằm nâng cao chất lượng inference.

    Các cải tiến chính:
    - Tiền xử lý CLAHE (tuỳ chọn)
    - Bật augmentation trong inference (augment=True) để làm TTA nhẹ
    - Dùng half precision khi có GPU hỗ trợ
    - Fuse model và chuyển device đúng
    """
    logs = []

    if images is None or len(images) == 0:
        return [], [], [], [], "❗ Bạn chưa tải ảnh.", "❗ Bạn chưa tải ảnh."

    final_weights = (weights_path or "").strip()
    if weights_file:
        try:
            # gr.File with type='filepath' returns path-like string in .name
            final_weights = weights_file.name if hasattr(weights_file, 'name') else str(weights_file)
        except Exception:
            pass
    if not final_weights:
        msg = "❗ Bạn chưa chọn/nhập trọng số (best.pt). Hãy nhập đường dẫn hoặc chọn file."
        return [], [], [], [], msg, msg

    # Tải model
    try:
        model = load_model(final_weights, device, force_half=force_half)
    except Exception as e:
        msg = f"❌ Lỗi tải model: {e}"
        return [], [], [], [], msg, msg

    # Ghi nhận xem đang chạy half hay không
    half_note = "(half precision ON)" if CURRENT_HALF else "(half precision OFF)"
    logs.append(f"✅ Model: {final_weights} trên thiết bị: {CURRENT_DEVICE} {half_note}")

    saved_paths = []
    if save_outputs:
        if not out_dir:
            out_dir = "runs/gui_pred"
        os.makedirs(out_dir, exist_ok=True)

    gallery = []
    box_rows = []
    per_img_count_rows = []
    overall_counter = Counter()

    names_override = parse_custom_names(custom_names_text)

    images_processed = 0

    # TTA/augment param
    augment_flag = True if tta else False

    for f in images:
        img_path = f.name if hasattr(f, 'name') else f
        bgr = cv2.imread(img_path)
        if bgr is None:
            logs.append(f"⚠️ Không đọc được ảnh: {img_path}")
            continue

        # tiền xử lý
        if use_clahe:
            bgr_proc = enhance_contrast_clahe_bgr(bgr)
        else:
            bgr_proc = bgr

        # chuẩn hóa kích thước: giữ nguyên tỉ lệ, cho model tự scale
        # gọi predict với source là np.ndarray (RGB) để tránh IO overhead
        try:
            results = model.predict(
                source=bgr_proc[:, :, ::-1],  # BGR->RGB
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=CURRENT_DEVICE or device,
                max_det=max_det,
                augment=augment_flag,  # bật TTA nhẹ
                verbose=False,
            )
        except Exception as e:
            logs.append(f"❌ Lỗi suy luận ảnh '{img_path}': {e}")
            continue

        if not results:
            logs.append(f"⚠️ Không có kết quả cho ảnh: {img_path}")
            continue

        res = results[0]

        # override tên lớp
        if names_override is None:
            names_src = getattr(res, 'names', None)
            if isinstance(names_src, dict):
                names_map = names_src
            elif isinstance(names_src, (list, tuple)):
                names_map = {i: str(n) for i, n in enumerate(names_src)}
            else:
                names_map = {}
        else:
            names_map = names_override

        # vẽ hộp lên bản sao ảnh (res.plot() trả về BGR numpy)
        try:
            plotted_bgr = res.plot()
        except Exception:
            # nếu plot() thất bại, fallback: dùng ảnh gốc
            plotted_bgr = bgr_proc

        # convert để hiển thị trong gradio (RGB)
        rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

        if save_outputs:
            base = os.path.basename(img_path)
            save_path = os.path.join(out_dir, base)
            try:
                cv2.imwrite(save_path, plotted_bgr)
                saved_paths.append(save_path)
            except Exception as e:
                logs.append(f"⚠️ Không lưu được '{save_path}': {e}")

        # Bảng box và đếm
        box_rows.extend(_result_to_table(res, img_path, names_map))
        img_counts = _counts_for_image(res, img_path, names_map)
        per_img_count_rows.extend(img_counts)
        for r in img_counts:
            overall_counter[r["lớp"]] += int(r["số lượng"])

        gallery.append((rgb, os.path.basename(img_path)))
        images_processed += 1

    # Tổng hợp
    overall_rows = [{"lớp": k, "tổng": int(v)} for k, v in sorted(overall_counter.items(), key=lambda x: (-x[1], x[0]))]
    total_dets = sum(overall_counter.values())
    top_str = ", ".join([f"{r['lớp']}: {r['tổng']}" for r in overall_rows[:5]]) if overall_rows else "(không có phát hiện)"
    summary_md = (
        f"**📊 TÓM TẮT**\n"
        f"- Ảnh đã xử lý: **{images_processed}**\n"
        f"- Tổng số đối tượng phát hiện: **{total_dets}**\n"
        f"- Phân bố top: {top_str}"
    )

    if save_outputs and saved_paths:
        logs.insert(0, f"✅ Đã lưu {len(saved_paths)} ảnh kết quả vào: {os.path.abspath(out_dir)}")
    if images_processed == 0 and not logs:
        logs.append("⚠️ Không có ảnh/kết quả hợp lệ.")

    cols_box = ["ảnh", "lớp", "độ tin cậy", "x1", "y1", "x2", "y2"]
    cols_img = ["ảnh", "lớp", "số lượng"]
    cols_all = ["lớp", "tổng"]

    box_tbl = _to_table_list(box_rows, cols_box)
    img_count_tbl = _to_table_list(per_img_count_rows, cols_img)
    overall_tbl = _to_table_list(overall_rows, cols_all)

    return gallery, box_tbl, img_count_tbl, overall_tbl, summary_md, "\n".join(logs)


# ================== GIAO DIỆN GRADIO (giữ gần giống bản gốc) ==================

custom_css = """
/* Giữ CSS nhẹ, dùng theme Soft nếu có */
.header-title { font-weight: 800; font-size: 28px; }
"""

try:
    soft = gr.themes.Soft()
except Exception:
    soft = None

with gr.Blocks(title="YOLO Inference – Improved", theme=soft, css=custom_css) as demo:
    gr.HTML('<div class="header-title">🧠 YOLO – Kiểm tra hình ảnh (Ultralytics) — Improved</div>')
    gr.Markdown('<span class="small-hint">Cải tiến inference: TTA, CLAHE, Half precision (GPU)</span>')

    with gr.Row():
        weights_file = gr.File(label="Chọn trọng số (.pt/.ptn)", file_types=[".pt", ".ptn"], type="filepath")
        images = gr.Files(type="filepath", file_types=["image"], label="Kéo thả nhiều ảnh hoặc bấm 'Upload'…")

    with gr.Row():
        conf = gr.Slider(0.01, 1.0, value=0.25, step=0.01, label="Ngưỡng tự tin (conf)")
        run_btn = gr.Button("🚀 Chạy suy luận", variant="primary")

    with gr.Accordion("⚙️ Nâng cao (tuỳ chọn)", open=False):
        with gr.Row():
            weights_path = gr.Textbox(
                label="Đường dẫn trọng số (nếu muốn nhập tay)",
                value="",
                placeholder="vd: /path/to/best.pt",
            )
            device = gr.Dropdown(
                label="Thiết bị",
                choices=["cpu", "0", "1", "0,1"],
                value="0" if torch.cuda.is_available() else "cpu",
                info="Chọn GPU index (0/1/...) hoặc cpu",
            )
        with gr.Row():
            iou = gr.Slider(0.0, 1.0, value=0.45, step=0.01, label="Ngưỡng IoU")
            imgsz = gr.Slider(256, 1536, value=640, step=32, label="Kích thước ảnh (imgsz)")
            max_det = gr.Slider(10, 3000, value=300, step=10, label="Số box tối đa / ảnh")
        with gr.Row():
            custom_names = gr.Textbox(
                label="Tên lớp tuỳ chọn (cách nhau bởi dấu phẩy)",
                placeholder="vd: meo,cho,ca (để trống = dùng tên lớp trong model)",
            )
            save_outputs = gr.Checkbox(label="Lưu ảnh kết quả", value=True)
            out_dir = gr.Textbox(label="Thư mục lưu", value="runs/gui_pred")
        with gr.Row():
            use_clahe = gr.Checkbox(label="Tiền xử lý CLAHE (tăng tương phản)", value=True)
            tta = gr.Checkbox(label="Bật TTA (augmentation khi inference)", value=True)
            force_half = gr.Checkbox(label="Dùng half precision nếu GPU hỗ trợ", value=True)

    with gr.Tabs():
        with gr.TabItem("Kết quả ảnh"):
            gallery = gr.Gallery(label="Ảnh kết quả (nhấn để phóng to)", show_label=True, columns=3)
        with gr.TabItem("Bảng BOX"):
            table_boxes = gr.Dataframe(headers=["ảnh", "lớp", "độ tin cậy", "x1", "y1", "x2", "y2"], label="Danh sách box", interactive=False)
        with gr.TabItem("Đếm theo ảnh"):
            table_img = gr.Dataframe(headers=["ảnh", "lớp", "số lượng"], label="Số lượng theo từng ảnh", interactive=False)
        with gr.TabItem("Tổng hợp"):
            table_all = gr.Dataframe(headers=["lớp", "tổng"], label="Tổng số lượng theo lớp (tất cả ảnh)", interactive=False)
            summary = gr.Markdown()
        with gr.TabItem("Nhật ký / Log"):
            log = gr.Textbox(label="Log", lines=12)

    run_btn.click(
        fn=predict_images,
        inputs=[
            weights_path,
            device,
            weights_file,
            custom_names,
            images,
            conf,
            iou,
            imgsz,
            max_det,
            save_outputs,
            out_dir,
            use_clahe,
            tta,
            force_half,
        ],
        outputs=[gallery, table_boxes, table_img, table_all, summary, log],
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "127.0.0.1")

    print("================= GRADIO START =================")
    print(f"Mở trình duyệt tới: http://{host}:{port}")
    print("Nếu không tự mở, copy URL trên vào Chrome.")

    demo.queue()
    demo.launch(
        server_name=host,
        server_port=port,
        inbrowser=True,
        share=False,
        debug=True,
        show_error=True,
    )
