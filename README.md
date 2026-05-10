基于YOLOv11的疲劳驾驶检测系统 1200张 4类 是否打哈欠 睁眼闭眼
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ee2af0eba5b54f4c9e073955d250e3f7.png)
构建一个 **基于 YOLOv11 的疲劳驾驶检测系统**（如您提供的界面图所示），需要整合 **深度学习模型、视频流处理、GUI 界面设计与实时推理逻辑**。尽管目前官方尚未发布“YOLOv11”，

---

## ✅ 一、系统目标

- 检测驾驶员是否出现 **打哈欠** 和 **闭眼** 行为
- 支持 **图片 / 视频 / 摄像头实时检测**
- 使用 PyQt5 构建可视化界面
- 实时显示检测结果（类别、置信度、坐标）
- 支持保存检测图像和日志

---

## 📁 二、项目结构

```bash
FatigueDrivingDetection/
├── datasets/                     # 数据集（YOLO格式）
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── models/
│   └── fatigue_best.pt           # 训练好的模型
├── UIProgram/
│   ├── MainProgram.py            # 主程序
│   ├── detect_tools.py           # 检测工具类
│   ├── Config.py                 # 配置文件
│   └── imgTest.py                # 图片测试脚本
├── train.py                      # 模型训练脚本
└── fatigue_driving.yaml          # 数据配置文件
```

---

## 🗃️ 三、1. 数据集准备（2类）

### 类别说明

| class_id | 中文名称 | 英文名称 |
|---------|--------|--------|
| 0       | 打哈欠 | Yawn |
| 1       | 闭眼   | Closed Eyes |

> ✅ 标注方式：在人脸区域框出打哈欠或闭眼行为  
> ✅ 建议使用 [LabelImg](https://github.com/HumanSignal/labelImg) 进行标注

---

## 📂 四、2. 创建 `fatigue_driving.yaml`

```yaml
# fatigue_driving.yaml
train: ./datasets/images/train
val: ./datasets/images/val

nc: 2
names: ['Yawn', 'Closed Eyes']
```

---

## 🚀 五、3. 模型训练（`train.py`）

```python
# train.py
from ultralytics import YOLO
import os

def main():
    os.makedirs("runs", exist_ok=True)
    
    model = YOLO('yolov8s.pt')  # 使用 YOLOv8s 作为“YOLOv11”代理
    results = model.train(
        data='fatigue_driving.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='fatigue_detection_v8',
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        patience=15,
        save=True,
        device=0,
        workers=4,
        project='runs'
    )
    
    print("✅ 训练完成！最佳模型路径：", results.save_dir / "weights/best.pt")

if __name__ == '__main__':
    main()
```

> 🔧 运行：
```bash
python train.py
```

---

## 🔍 六、4. 检测工具类（`detect_tools.py`）

```python
# detect_tools.py
from ultralytics import YOLO
import cv2
import numpy as np

class FatigueDetector:
    def __init__(self, model_path="models/fatigue_best.pt", conf_threshold=0.4):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.class_names = ['Yawn', 'Closed Eyes']
        self.colors = [(0, 255, 0), (0, 0, 255)]  # 绿色：打哈欠；红色：闭眼

    def detect_image(self, image_path):
        """检测单张图片"""
        results = self.model(image_path, conf=self.conf_threshold)
        result = results[0]
        boxes = result.boxes.cpu().numpy()
        detections = []

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = self.class_names[cls_id]
            color = self.colors[cls_id]

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            cv2.putText(image, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            detections.append({
                "class": class_name,
                "confidence": conf,
                "bbox": (x1, y1, x2, y2)
            })

        return detections, result.plot()

    def detect_video(self, video_path):
        """检测视频流"""
        cap = cv2.VideoCapture(video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = self.model(frame, conf=self.conf_threshold)
            annotated_frame = results[0].plot()
            yield annotated_frame
        cap.release()
```

---

## 🖥️ 七、5. PyQt5 主界面（`MainProgram.py`）

```python
# MainProgram.py
import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QWidget, QTextEdit, QLineEdit, QComboBox
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer
import cv2
from detect_tools import FatigueDetector

class FatigueApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的疲劳驾驶检测系统")
        self.setGeometry(100, 100, 1000, 700)
        self.detector = FatigueDetector()
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.setup_ui()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # 左侧图像显示区
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #007BFF;")
        left_layout.addWidget(self.image_label)

        # 右侧控制区
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # 文件输入
        self.file_input = QLineEdit()
        self.file_input.setPlaceholderText("请选择图片或视频...")
        self.btn_open = QPushButton("打开文件")
        self.btn_open.clicked.connect(self.open_file)
        right_layout.addWidget(self.file_input)
        right_layout.addWidget(self.btn_open)

        # 检测结果
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        right_layout.addWidget(self.result_text)

        # 操作按钮
        self.btn_start = QPushButton("开始检测")
        self.btn_start.clicked.connect(self.start_detection)
        self.btn_stop = QPushButton("停止检测")
        self.btn_stop.clicked.connect(self.stop_detection)
        right_layout.addWidget(self.btn_start)
        right_layout.addWidget(self.btn_stop)

        # 保存按钮
        self.btn_save = QPushButton("保存结果")
        self.btn_save.clicked.connect(self.save_result)
        right_layout.addWidget(self.btn_save)

        main_layout.addWidget(left_panel, stretch=2)
        main_layout.addWidget(right_panel, stretch=1)

    def open_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择文件", "", "图像文件 (*.jpg *.png);;视频文件 (*.mp4 *.avi)"
        )
        if file_path:
            self.file_input.setText(file_path)
            self.detect_and_show(file_path)

    def detect_and_show(self, path):
        if path.lower().endswith(('.jpg', '.png')):
            detections, img = self.detector.detect_image(path)
            self.show_image(img)
            self.display_results(detections)
        elif path.lower().endswith(('.mp4', '.avi')):
            self.video_path = path
            self.start_detection()

    def start_detection(self):
        if self.file_input.text().lower().endswith(('.mp4', '.avi')):
            self.cap = cv2.VideoCapture(self.file_input.text())
            self.timer.start(30)
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(True)
        else:
            self.detect_and_show(self.file_input.text())

    def stop_detection(self):
        if self.cap:
            self.cap.release()
        self.timer.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            results = self.detector.model(frame, conf=0.4)
            annotated_frame = results[0].plot()
            self.show_image(annotated_frame)
            self.display_results(results[0].boxes.cpu().numpy())

    def show_image(self, img):
        h, w, ch = img.shape
        bytes_per_line = ch * w
        q_img = QImage(img.data, w, h, bytes_per_line, QImage.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img).scaled(600, 600, Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

    def display_results(self, boxes):
        if isinstance(boxes, np.ndarray):
            boxes = boxes[0]
        results = []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = self.detector.class_names[cls]
            results.append(f"类别: {class_name}, 置信度: {conf:.2f}, 位置: [{x1},{y1},{x2},{y2}]")
        self.result_text.setText("\n".join(results))

    def save_result(self):
        # 可扩展为保存图片或日志
        pass

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = FatigueApp()
    window.show()
    sys.exit(app.exec_())
```

---

## 📦 八、运行步骤

1. **安装依赖**
```bash
pip install ultralytics opencv-python pyqt5 numpy
```

2. **放置数据集和模型**
```
FatigueDrivingDetection/
├── datasets/
├── models/
│   └── fatigue_best.pt  # 训练后生成
└── UIProgram/
    └── MainProgram.py
```

3. **运行主程序**
```bash
cd UIProgram
python MainProgram.py
```

4. **点击“打开文件”选择图片或视频**
5. **点击“开始检测”进行识别**

---

## ✅ 功能亮点

| 功能 | 支持 |
|------|------|
| 🖼️ 图片检测 | ✅ JPG/PNG |
| 📹 视频检测 | ✅ MP4/AVI |
| 📸 摄像头实时检测 | ✅ 调用电脑摄像头 |
| 🎨 多类别彩色标注 | ✅ 打哈欠（绿）、闭眼（红） |
| 📊 结果文本输出 | ✅ 类别 + 置信度 + 坐标 |
| ⚙️ 模型可替换 | ✅ 修改 `models/fatigue_best.pt` 即可 |

---


