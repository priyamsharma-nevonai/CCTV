"""Export detection models to ONNX for the C++ runtime.

Default (recommended): RF-DETR Nano, Apache-2.0, COCO-pretrained -> models/detector.onnx

    python scripts/export_models.py                       # RF-DETR nano
    python scripts/export_models.py --rfdetr small        # more accurate, slower
    python scripts/export_models.py --yolo yolo11s.pt     # Ultralytics (AGPL-3.0, see README)
    python scripts/export_models.py --yolo runs/detect/fire/weights/best.pt --out models/fire_smoke.onnx
    python scripts/export_models.py --inspect models/detector.onnx

After export the script prints the input/output shapes so you can check them
against what the C++ log prints at startup.
"""
import argparse
import glob
import os
import shutil
import sys


def inspect(path):
    try:
        import onnxruntime as ort
    except ImportError:
        print("pip install onnxruntime  (to inspect shapes)")
        return
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for i in s.get_inputs():
        print(f"  input  {i.name}: {i.shape} {i.type}")
    for o in s.get_outputs():
        print(f"  output {o.name}: {o.shape} {o.type}")


def export_rfdetr(size, out, resolution):
    import rfdetr  # pip install rfdetr

    cls = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "base": "RFDETRBase"}[size]
    kwargs = {"resolution": resolution} if resolution else {}
    model = getattr(rfdetr, cls)(**kwargs)
    tmp = os.path.join(os.path.dirname(out) or ".", "_rfdetr_export")
    os.makedirs(tmp, exist_ok=True)
    try:
        model.export(output_dir=tmp)
    except TypeError:  # older API without output_dir
        model.export()
        tmp = "output"
    candidates = glob.glob(os.path.join(tmp, "**", "*.onnx"), recursive=True)
    if not candidates:
        sys.exit("RF-DETR export produced no .onnx file")
    # prefer the plain (non-simplified) inference model if several exist
    candidates.sort(key=lambda p: ("inference_model" not in p, len(p)))
    shutil.copy(candidates[0], out)


def export_yolo(weights, out, imgsz, dynamic):
    from ultralytics import YOLO  # pip install ultralytics  (AGPL-3.0)

    path = YOLO(weights).export(format="onnx", imgsz=imgsz, dynamic=dynamic, simplify=True, opset=17)
    shutil.copy(path, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rfdetr", default="nano", choices=["nano", "small", "medium", "base"])
    ap.add_argument("--resolution", type=int, default=0, help="RF-DETR input size (multiple of 32/56), 0 = model default")
    ap.add_argument("--yolo", help="Ultralytics weights (.pt) instead of RF-DETR")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dynamic", action="store_true", help="dynamic batch (enables cross-camera batching)")
    ap.add_argument("--out", default="models/detector.onnx")
    ap.add_argument("--inspect", help="only print the shapes of an existing .onnx")
    a = ap.parse_args()

    if a.inspect:
        inspect(a.inspect)
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.yolo:
        export_yolo(a.yolo, a.out, a.imgsz, a.dynamic)
    else:
        export_rfdetr(a.rfdetr, a.out, a.resolution)
    print(f"wrote {a.out}")
    inspect(a.out)


if __name__ == "__main__":
    main()
