import argparse
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

model = None

CLASS_INFO = {
    0: ("✓ В каске", (0, 255, 0), False),      # Hardhat
    1: ("⚠ НЕТ КАСКИ!", (255, 0, 0), True),    # NO-Hardhat
}
CLASS_NAMES = ["Hardhat", "NO-Hardhat"]


def load_model(weights_path: str):
    global model
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")
    model = YOLO(weights_path)
    return model


def detect_and_annotate(image: np.ndarray, conf_threshold: float, iou_threshold: float):

    if model is None:
        raise RuntimeError("Модель не загружена")

    start_time = time.perf_counter()
    results = model.predict(
        image,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )
    processing_time_ms = (time.perf_counter() - start_time) * 1000

    detections = []
    if results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id not in CLASS_INFO:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            detections.append({
                "class": CLASS_NAMES[cls_id],
                "class_id": cls_id,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "violation": CLASS_INFO[cls_id][2],
            })


    total_people = len(detections)
    violations_no_hardhat = sum(1 for d in detections if d["class_id"] == 1)
    violations_no_vest = 0

    statistics = {
        "total_people": total_people,
        "violations_no_hardhat": violations_no_hardhat,
        "violations_no_vest": violations_no_vest,
        "processing_time_ms": round(processing_time_ms, 2),
    }

    pil_img = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls_id = det["class_id"]
        text, color_rgb, _ = CLASS_INFO[cls_id]
        text += f" {det['confidence']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=3)
        bbox = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle(bbox, fill=color_rgb)
        draw.text((x1, y1), text, fill=(255, 255, 255), font=font)

    annotated_image = np.array(pil_img)
    return annotated_image, statistics, detections


def gradio_detect(image, conf_thresh, iou_thresh):
    if image is None:
        return None, "Загрузите изображение"
    if model is None:
        return image, "Модель не загружена. Загрузите веса через интерфейс."
    try:
        annotated, stats, _ = detect_and_annotate(image, conf_thresh, iou_thresh)
        text = (f"👥 Обнаружено людей: {stats['total_people']}\n"
                f"⚠ Нарушений каски: {stats['violations_no_hardhat']}\n"
                f"⏱ Время: {stats['processing_time_ms']} мс")
        return annotated, text
    except Exception as e:
        return image, f"Ошибка: {str(e)}"


def gradio_clear():
    return None, ""


def gradio_load_model(file):
    if file is None:
        return "Файл не выбран"
    try:
        load_model(file.name)
        return f"Модель успешно загружена: {Path(file.name).name}"
    except Exception as e:
        return f"Ошибка загрузки модели: {str(e)}"


def create_gradio_interface():
    with gr.Blocks(title="Система обнаружения нарушений СИЗ") as demo:
        gr.Markdown("# 🪖 Система обнаружения нарушений СИЗ (каски)")
        gr.Markdown("Загрузите изображение, настройте пороги и нажмите **Обнаружить нарушения**")

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(label="Изображение", type="numpy")
                conf_slider = gr.Slider(0.25, 0.75, value=0.5, step=0.05, label="Порог уверенности (confidence)")
                iou_slider = gr.Slider(0.3, 0.7, value=0.5, step=0.05, label="Порог IoU")
                detect_btn = gr.Button("Обнаружить нарушения", variant="primary")
                clear_btn = gr.Button("Очистить всё", variant="secondary")
            with gr.Column():
                image_output = gr.Image(label="Результат детекции", type="numpy")
                stats_output = gr.Textbox(label="Статистика", lines=4)

        gr.Markdown("### Загрузка другой модели")
        with gr.Row():
            model_file = gr.File(label="Выберите файл .pt", file_types=[".pt"])
            load_btn = gr.Button("Загрузить модель")
            model_status = gr.Textbox(label="Статус модели", interactive=False)

        detect_btn.click(fn=gradio_detect,
                         inputs=[image_input, conf_slider, iou_slider],
                         outputs=[image_output, stats_output])
        clear_btn.click(fn=gradio_clear, outputs=[image_input, stats_output])
        load_btn.click(fn=gradio_load_model, inputs=[model_file], outputs=[model_status])

        if model is not None:
            model_status.value = "Модель загружена (Hardhat / NO-Hardhat)"
        else:
            model_status.value = "Модель не загружена. Используйте загрузку."

    return demo


def create_fastapi_app():
    fast_app = FastAPI(title="Hard Hat Detection API", description="API для детекции касок")
    fast_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fast_app.post("/api/detect", response_model=dict)
    async def api_detect(
        file: UploadFile = File(...),
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
    ):
        if model is None:
            raise HTTPException(status_code=503, detail="Модель не загружена")
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=400, detail="Не удалось декодировать изображение")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        try:
            _, statistics, detections = detect_and_annotate(
                image, conf_threshold, iou_threshold
            )
            return {
                "success": True,
                "detections": detections,
                "statistics": statistics,
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return fast_app


def main():
    parser = argparse.ArgumentParser(description="Веб-приложение для детекции касок")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Путь к весам модели")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Хост для сервера")
    parser.add_argument("--port", type=int, default=8000, help="Порт для сервера")
    args = parser.parse_args()

    if Path(args.model).exists():
        try:
            load_model(args.model)
            print(f"Загружена модель: {args.model}")
        except Exception as e:
            print(f"Не удалось загрузить модель {args.model}: {e}")
    else:
        print(f"Модель по умолчанию {args.model} не найдена. Загрузите веса через интерфейс.")

    gradio_app = create_gradio_interface()
    fast_app = create_fastapi_app()
    app = gr.mount_gradio_app(fast_app, gradio_app, path="/")

    print(f"Запуск сервера на http://{args.host}:{args.port}")
    print("Gradio UI доступен по адресу: http://localhost:{}/".format(args.port))
    print("Swagger API документация: http://localhost:{}/docs".format(args.port))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()