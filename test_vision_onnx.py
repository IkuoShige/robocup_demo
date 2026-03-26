#!/usr/bin/env python3
"""Test script for running YOLOv8 ONNX detection + segmentation on amd64 (no CUDA).

Replicates the C++ post-processing logic from:
  src/vision/src/model/onnx/detection_impl.cpp
  src/vision/src/model/onnx/segmentation_impl.cpp
"""

import sys
import time
import numpy as np
import cv2
import onnxruntime as ort

CLASS_LABELS = ["Ball", "Goalpost", "Person", "LCross", "TCross", "XCross", "PenaltyPoint", "Opponent", "BRMarker"]
COLORS = [(0, 165, 255), (255, 255, 255), (0, 0, 255), (255, 0, 0), (0, 255, 0),
          (255, 255, 0), (255, 0, 255), (0, 128, 255), (128, 0, 128)]

DET_MODEL = "src/vision/model/sim_data_det_0126.onnx"
SEG_MODEL = "src/vision/model/sim_data_seg_0126.onnx"
CONF_THRESH = 0.2
NMS_THRESH = 0.4


def preprocess(img, input_size):
    """Matches C++ PreProcess: letterbox resize preserving aspect ratio, pad with black."""
    dst = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    iw, ih = input_size  # (width, height)

    if w >= h:
        scale = w / iw
        new_w, new_h = iw, int(h / scale)
    else:
        scale = h / ih
        new_w, new_h = int(w / scale), ih

    dst = cv2.resize(dst, (new_w, new_h))
    padded = np.zeros((ih, iw, 3), dtype=np.uint8)
    padded[:new_h, :new_w] = dst
    return padded, scale


def blob_from_image(img):
    """CHW float32 normalized to [0,1]. Matches C++ BlobFromImage."""
    img = img.astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)


def run_detection(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: cannot read {image_path}")
        return None, None

    print(f"Input image: {img.shape[1]}x{img.shape[0]}")

    sess = ort.InferenceSession(DET_MODEL)
    input_info = sess.get_inputs()[0]
    _, _, ih, iw = input_info.shape
    input_size = (iw, ih)
    print(f"Detection model input: {iw}x{ih}")

    processed, resize_scale = preprocess(img, input_size)
    blob = blob_from_image(processed)

    t0 = time.time()
    outputs = sess.run(None, {input_info.name: blob})
    t1 = time.time()
    print(f"Detection inference: {(t1-t0)*1000:.1f} ms")

    # output0: (1, 4+num_classes, num_anchors) -> transpose to (num_anchors, 4+num_classes)
    raw = outputs[0][0].T  # (2100, 13)
    num_classes = raw.shape[1] - 4

    boxes, confidences, class_ids = [], [], []
    img_h, img_w = img.shape[:2]

    for i in range(raw.shape[0]):
        scores = raw[i, 4:]
        class_id = np.argmax(scores)
        conf = scores[class_id]
        if conf < CONF_THRESH:
            continue

        cx, cy, w, h = raw[i, :4]
        left = int((cx - 0.5 * w) * resize_scale)
        top = int((cy - 0.5 * h) * resize_scale)
        width = int(w * resize_scale)
        height = int(h * resize_scale)

        if left < 0 or left > img_w - 1:
            continue
        if top < 0 or top > img_h - 1:
            continue

        right = min(img_w - 1, left + width)
        bottom = min(img_h - 1, top + height)
        width = right - left
        height = bottom - top
        if width < 3 or height < 3:
            continue

        boxes.append([left, top, width, height])
        confidences.append(float(conf))
        class_ids.append(int(class_id))

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESH, NMS_THRESH)
    if len(indices) == 0:
        print("No detections found.")
        return img, []

    detections = []
    for i in indices.flatten():
        det = {
            "bbox": boxes[i],
            "confidence": confidences[i],
            "class_id": class_ids[i],
            "class_name": CLASS_LABELS[class_ids[i]] if class_ids[i] < len(CLASS_LABELS) else f"class_{class_ids[i]}"
        }
        detections.append(det)

    return img, detections


def run_segmentation(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, None

    sess = ort.InferenceSession(SEG_MODEL)
    input_info = sess.get_inputs()[0]
    _, _, ih, iw = input_info.shape
    input_size = (iw, ih)
    print(f"Segmentation model input: {iw}x{ih}")

    processed, resize_scale = preprocess(img, input_size)
    blob = blob_from_image(processed)

    t0 = time.time()
    outputs = sess.run(None, {input_info.name: blob})
    t1 = time.time()
    print(f"Segmentation inference: {(t1-t0)*1000:.1f} ms")

    # output0: (1, 4+num_classes+32, num_anchors)
    # output1: (1, 32, mask_h, mask_w) - proto masks
    det_raw = outputs[0][0].T  # (num_anchors, channels)
    proto = outputs[1][0]  # (32, mask_h, mask_w)
    mask_h, mask_w = proto.shape[1], proto.shape[2]

    num_channels = det_raw.shape[1]
    num_classes = num_channels - 4 - 32

    boxes, confidences, class_ids, mask_coeffs_list = [], [], [], []
    img_h, img_w = img.shape[:2]

    for i in range(det_raw.shape[0]):
        scores = det_raw[i, 4:4+num_classes]
        class_id = np.argmax(scores)
        conf = scores[class_id]
        if conf < CONF_THRESH:
            continue

        cx, cy, w, h = det_raw[i, :4]
        left = int((cx - 0.5 * w) * resize_scale)
        top = int((cy - 0.5 * h) * resize_scale)
        width = int(w * resize_scale)
        height = int(h * resize_scale)

        left = max(0, min(left, img_w - 1))
        top = max(0, min(top, img_h - 1))
        right = min(img_w, left + width)
        bottom = min(img_h, top + height)
        width = right - left
        height = bottom - top

        if width >= 3 and height >= 3:
            boxes.append([left, top, width, height])
            confidences.append(float(conf))
            class_ids.append(int(class_id))
            mask_coeffs_list.append(det_raw[i, 4+num_classes:].copy())

    indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESH, NMS_THRESH)
    if len(indices) == 0:
        print("No segmentation detections found.")
        return img, []

    results = []
    for i in indices.flatten():
        coeffs = mask_coeffs_list[i]  # (32,)
        # mask = sigmoid(coeffs @ proto_reshaped)
        proto_flat = proto.reshape(32, -1)  # (32, mask_h*mask_w)
        mask_flat = coeffs @ proto_flat  # (mask_h*mask_w,)
        mask_2d = 1.0 / (1.0 + np.exp(-mask_flat.reshape(mask_h, mask_w)))

        # Resize to model input size
        mask_resized = cv2.resize(mask_2d.astype(np.float32), (iw, ih))

        # Crop to bbox region in input coords
        bx, by, bw, bh = boxes[i]
        ml = max(0, min(int(bx / resize_scale), iw - 1))
        mt = max(0, min(int(by / resize_scale), ih - 1))
        mr = min(iw, int((bx + bw) / resize_scale))
        mb = min(ih, int((by + bh) / resize_scale))

        if mr > ml and mb > mt:
            cropped = mask_resized[mt:mb, ml:mr]
            final_mask = cv2.resize(cropped, (bw, bh))
            binary = (final_mask > 0.5).astype(np.uint8) * 255
        else:
            binary = np.zeros((bh, bw), dtype=np.uint8)

        results.append({
            "bbox": boxes[i],
            "confidence": confidences[i],
            "class_id": class_ids[i],
            "class_name": CLASS_LABELS[class_ids[i]] if class_ids[i] < len(CLASS_LABELS) else f"class_{class_ids[i]}",
            "mask": binary
        })

    return img, results


def draw_results(img, detections, seg_results=None):
    out = img.copy()

    # Draw segmentation masks first (semi-transparent)
    if seg_results:
        overlay = out.copy()
        for res in seg_results:
            bx, by, bw, bh = res["bbox"]
            color = COLORS[res["class_id"] % len(COLORS)]
            mask = res["mask"]
            if mask is not None and mask.shape[0] == bh and mask.shape[1] == bw:
                roi = overlay[by:by+bh, bx:bx+bw]
                mask_bool = mask > 127
                roi[mask_bool] = (np.array(color) * 0.5 + roi[mask_bool] * 0.5).astype(np.uint8)
        cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)

    # Draw detection boxes
    for det in (detections or []):
        bx, by, bw, bh = det["bbox"]
        color = COLORS[det["class_id"] % len(COLORS)]
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), color, 2)
        label = f"{det['class_name']}: {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (bx, by - th - 6), (bx + tw, by), color, -1)
        cv2.putText(out, label, (bx, by - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return out


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else "test_image.png"

    print("=" * 50)
    print("Running Detection...")
    print("=" * 50)
    img, detections = run_detection(image_path)
    if detections is not None:
        print(f"\nDetections: {len(detections)}")
        for d in detections:
            print(f"  {d['class_name']:15s} conf={d['confidence']:.3f}  bbox={d['bbox']}")

    print()
    print("=" * 50)
    print("Running Segmentation...")
    print("=" * 50)
    img2, seg_results = run_segmentation(image_path)
    if seg_results is not None:
        print(f"\nSegmentations: {len(seg_results)}")
        for s in seg_results:
            print(f"  {s['class_name']:15s} conf={s['confidence']:.3f}  bbox={s['bbox']}")

    # Draw and save
    if img is not None:
        out = draw_results(img, detections, seg_results)
        out_path = image_path.rsplit(".", 1)[0] + "_result.png"
        cv2.imwrite(out_path, out)
        print(f"\nResult saved to: {out_path}")


if __name__ == "__main__":
    main()
