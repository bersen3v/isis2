source venv/bin/activate
python app.py --model models/best.pt
python train.py --epochs 50 --batch 16 --model yolov8s.pt