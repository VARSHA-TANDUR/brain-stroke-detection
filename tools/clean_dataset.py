import os
import shutil
import argparse
import csv
import uuid
from PIL import Image
import numpy as np

try:
    from tensorflow.keras.models import load_model
except Exception as e:
    load_model = None

# Default model paths to try
MODEL_PATHS = [
    "best_stroke_model.h5",
    "stroke_model.h5",
    os.path.join("models", "stroke_model.h5")
]

DEFAULT_IMAGE_SIZE = (224, 224)


def find_model():
    if load_model is None:
        return None
    for p in MODEL_PATHS:
        if os.path.exists(p):
            try:
                m = load_model(p)
                return m, p
            except Exception as e:
                print(f"Failed to load model at {p}: {e}")
    return None


def infer_image_size(model):
    try:
        inp = model.input_shape
        if inp and len(inp) >= 4:
            # (None, H, W, C)
            h = inp[1]
            w = inp[2]
            if isinstance(h, int) and isinstance(w, int):
                return (w, h)
    except Exception:
        pass
    return DEFAULT_IMAGE_SIZE


def preprocess(path, mode, target_size):
    img = Image.open(path).convert('RGB')
    img = img.resize((int(target_size[0]), int(target_size[1])))
    arr = np.asarray(img).astype('float32')
    if mode == 0:
        arr = arr / 255.0
    elif mode == 1:
        arr = (arr / 127.5) - 1.0
    elif mode == 2:
        mean = np.array([123.68, 116.779, 103.939], dtype='float32')
        arr = arr - mean
    arr = np.expand_dims(arr, 0)
    return arr


def safe_move(src, dst_folder):
    os.makedirs(dst_folder, exist_ok=True)
    base = os.path.basename(src)
    dst = os.path.join(dst_folder, base)
    if os.path.exists(dst):
        name, ext = os.path.splitext(base)
        dst = os.path.join(dst_folder, f"{name}_{uuid.uuid4().hex}{ext}")
    shutil.move(src, dst)
    return dst


def run(args):
    if load_model is None:
        print("TensorFlow is not available in this environment. Install tensorflow in your venv and re-run this script.")
        return

    found = find_model()
    if found is None:
        print("No model found in expected paths:", MODEL_PATHS)
        return
    model, model_path = found
    print(f"Loaded model: {model_path}")

    image_size = infer_image_size(model)
    print(f"Inferred image size (width,height): {image_size}")

    dataset_root = args.dataset
    stroke_folder = os.path.join(dataset_root, 'Stroke')
    normal_folder = os.path.join(dataset_root, 'Normal')

    if not os.path.exists(stroke_folder) or not os.path.exists(normal_folder):
        print('Dataset folders not found. Expected:', stroke_folder, normal_folder)
        return

    # Prepare list of files
    def list_images(folder):
        return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    stroke_files = list_images(stroke_folder)
    normal_files = list_images(normal_folder)
    total = len(stroke_files) + len(normal_files)
    print(f"Found {len(stroke_files)} images in Stroke and {len(normal_files)} images in Normal (total {total})")

    results = []  # rows for CSV: filename,orig_folder,pred_label,prob,action

    # optionally create backup
    backup_dir = None
    if args.backup:
        backup_dir = os.path.join(os.getcwd(), 'dataset_backup')
        if os.path.exists(backup_dir):
            print('Backup dir already exists:', backup_dir)
        else:
            shutil.copytree(dataset_root, backup_dir)
            print('Created dataset backup at', backup_dir)

    def predict_file(path):
        x = preprocess(path, args.preprocess_mode, image_size)
        p = model.predict(x)
        p = np.asarray(p)
        if p.ndim == 2 and p.shape[0] >= 1:
            out = p[0]
        else:
            out = p.flatten()
        prob = float(out[0]) if out.size == 1 else float(out.max())
        label = 'Stroke' if prob >= args.threshold else 'Normal'
        return label, prob

    # Process stroke folder
    for f in stroke_files:
        pred_label, prob = predict_file(f)
        action = 'keep'
        if pred_label != 'Stroke':
            action = 'mislabelled'
            if args.action == 'move':
                dst = safe_move(f, normal_folder)
                action = f'moved_to:{dst}'
            elif args.action == 'delete':
                if not args.yes:
                    action = 'would_delete'
                else:
                    os.remove(f)
                    action = 'deleted'
        results.append([f, 'Stroke', pred_label, prob, action])

    # Process normal folder
    for f in normal_files:
        pred_label, prob = predict_file(f)
        action = 'keep'
        if pred_label != 'Normal':
            action = 'mislabelled'
            if args.action == 'move':
                dst = safe_move(f, stroke_folder)
                action = f'moved_to:{dst}'
            elif args.action == 'delete':
                if not args.yes:
                    action = 'would_delete'
                else:
                    os.remove(f)
                    action = 'deleted'
        results.append([f, 'Normal', pred_label, prob, action])

    # Save CSV report
    report_path = os.path.join('tools', 'clean_report.csv')
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, 'w', newline='', encoding='utf-8') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(['filename', 'orig_folder', 'predicted_label', 'prob', 'action'])
        for r in results:
            writer.writerow(r)
    print('Saved report to', report_path)

    # print summary
    from collections import Counter
    actions = Counter([r[4] for r in results])
    print('Summary actions:')
    for k, v in actions.items():
        print(f'  {k}: {v}')

    mis = [r for r in results if r[4] != 'keep']
    print(f'Total mislabelled (based on model predictions): {len(mis)}')
    if args.action == 'delete' and not args.yes:
        print('\nNote: Deletion not performed because --yes was not passed. Re-run with --yes to confirm deletion.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Clean dataset folders by checking model predictions and moving/deleting mislabelled images.')
    parser.add_argument('--dataset', default='dataset', help='Path to dataset root containing Stroke/Normal')
    parser.add_argument('--action', choices=['report', 'move', 'delete'], default='report', help='What to do with mislabelled images')
    parser.add_argument('--backup', action='store_true', help='Create a backup copy of dataset before moving/deleting')
    parser.add_argument('--yes', action='store_true', help='Confirm destructive actions (delete)')
    parser.add_argument('--preprocess-mode', type=int, default=0, choices=[0,1,2], help='Preprocessing mode: 0=0..1,1=-1..1,2=ImageNet mean-sub')
    parser.add_argument('--threshold', type=float, default=0.8, help='Decision threshold for Stroke probability (default 0.8 = 80%)')
    args = parser.parse_args()
    run(args)
