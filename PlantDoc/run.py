"""Training, evaluation and single-image or directory prediction."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "smoke", "test", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data/dataset.yaml"))
    parser.add_argument("--device", default=None, help="cpu or GPU index, e.g. 0")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--no-color", action="store_true", help="Disable HSV augmentation")
    args = parser.parse_args()
    from ultralytics import YOLO
    root = Path("runs").resolve()
    common = dict(project=str(root), device=args.device, imgsz=args.size, workers=2)
    if args.mode in ("train", "smoke"):
        smoke = args.mode == "smoke"
        name = "smoke" if smoke else args.name
        if (root/name).exists():
            parser.error("Choose a fresh --name to preserve existing results.")
        if smoke:
            common["imgsz"] = 320
        model = YOLO(str(args.weights or "yolov8n.pt"))
        aug = dict(hsv_h=0., hsv_s=0., hsv_v=0.) if args.no_color else {}
        model.train(data=str(args.data.resolve()), name=name, seed=42,
                    deterministic=True, epochs=1 if smoke else args.epochs,
                    fraction=.02 if smoke else 1., batch=args.batch,
                    patience=10, plots=True, **aug, **common)
        print("Checkpoint:", model.trainer.best)
        return
    weights = args.weights or root/args.name/"weights/best.pt"
    if not weights.is_file():
        parser.error(f"Missing checkpoint: {weights}")
    model = YOLO(str(weights))
    if args.mode == "predict":
        if not args.source or not args.source.exists():
            parser.error("Specify an existing --source file or directory")
        for result in model.predict(source=str(args.source), conf=args.conf,
                                    stream=True, save=True, save_txt=True,
                                    save_conf=True, name=args.name+"-predictions", **common):
            print(result.path, len(result.boxes), "detections")
        return
    config = json.loads(args.data.read_text())
    if list(model.names.values()) != config["names"]:
        parser.error("Checkpoint and dataset labels differ")
    output = root/(args.name+"-test")
    if output.exists():
        parser.error("Test output already exists. Choose another --name and specify --weights.")
    metrics = model.val(data=str(args.data.resolve()), split="test", plots=True,
                        batch=args.batch, name=args.name+"-test", **common)
    box = metrics.box
    report = dict(precision=float(box.mp), recall=float(box.mr), mAP50=float(box.map50),
                  mAP75=float(box.map75), mAP50_95=float(box.map), per_class={})
    for i, label in enumerate(box.ap_class_index):
        report["per_class"][model.names[int(label)]] = dict(
            zip(["precision", "recall", "AP50", "AP50_95"], map(float, box.class_result(i))))
    target = output/"metrics.json"
    target.write_text(json.dumps(report, indent=2))
    print(target)


if __name__ == "__main__":
    main()
