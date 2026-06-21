from PyQt6.QtWidgets import QApplication, QMainWindow, QLabel, QSlider, QVBoxLayout, QHBoxLayout
from PyQt6.QtWidgets import QWidget, QPushButton, QFileDialog, QScrollArea, QInputDialog, QLineEdit, QFrame
from PyQt6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont
from PyQt6.QtCore import Qt, QRect, QRunnable, QObject, QThreadPool
from PyQt6.QtCore import pyqtSlot as Slot

import gui_utils as gui_utils
import cv2
import numpy as np

# Dealing with Python relative import issues
import sys
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from video_processing.detector import Detector, HandDetector, DetectorStatus
from video_processing.tracker import TrackerLightGlue, Tracker

import video_processing.utils.utils_math as utils
import video_processing.utils.visualize as visualize
from video_processing.fretboard import Fretboard

# Import zone detection functions
try:
    from video_processing.zone_detector import (
        FretZoneGenerator, HandBBoxGenerator, map_hand_to_fret_zone
    )
    ZONE_DETECTION_AVAILABLE = True
except ImportError:
    ZONE_DETECTION_AVAILABLE = False
    print("Warning: zone_detector module not available. Hand position detection will be disabled.")

from pathlib import Path
from tqdm import tqdm
import threading


class ImageWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Window")
        self.setGeometry(200, 200, 800, 600)

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.scroll_area = QScrollArea(self)
        self.scroll_area.setWidget(self.image_label)
        self.scroll_area.setWidgetResizable(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.scroll_area)
        layout.setContentsMargins(0, 0, 0, 0)
    
    def display(self, frame):
        frame = np.repeat(frame, 6, axis=0)
        if frame.ndim == 2:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        q_image = QImage(frame_rgb.data, frame_rgb.shape[1], frame_rgb.shape[0], frame_rgb.strides[0], QImage.Format.Format_RGB888)
        self.pixmap = QPixmap.fromImage(q_image)
        self.image_label.setPixmap(self.pixmap)

class ColoredSlider(QSlider):
    def __init__(self, orientation, *args, **kwargs):
        super().__init__(orientation, *args, **kwargs)
        self.colored_marks = {}

    def set_colored_marks(self, key, value):
        """
        Set the colored marks on the slider.
        marks: dict where keys are frame numbers (slider positions), and values are QColor objects
        """
        self.colored_marks[key] = value
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        for position, color in self.colored_marks.items():
            x = self._position_to_slider_x(position)
            painter.setPen(QPen(color, 2))
            painter.drawLine(x, self.rect().top(), x, self.rect().top()+2)
        painter.end()

    def _position_to_slider_x(self, position):
        """
        Convert a slider position to the x-coordinate on the slider track.
        """
        range_min, range_max = self.minimum(), self.maximum()
        slider_pos = (position - range_min) / (range_max - range_min) if range_max > range_min else 0
        return int(slider_pos * (self.width()))

class Worker(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        # Store constructor arguments (re-used for processing)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs

    @Slot()  # QtCore.Slot
    def run(self):
        self.fn(*self.args, **self.kwargs)

class VideoPlayer(QMainWindow):
    def __init__(self, detector, tracker, backup_tracker, hand_detector):
        super().__init__()
        
        self.setup_ui()

        self.is_images_cache = False # only works for short video
        self.frames_cache = None
        self.dir = None
        self.total_frames, self.frame_width, self.frame_height = None, None, None
        self.video_fps = None

        self.current_frame = None
        self.max_display_size = (720, 1080)
        self.drawing, self.drawing_enabled = False, False
        self.drawing_mode = None  # 'bb', 'lines', 'frets', 'boundary_redraw'
        self.start_pos, self.end_pos = None, None
        self.final_box = None
        self.fretboard_boundaries = []
        self.frets = []

        self.detector = detector
        self.tracker = tracker
        self.backup_tracker = backup_tracker
        self.hand_detector = hand_detector
        self.yolo_model = None

        self.detected_frames = dict()
        self.outlier_frames = []

        self.bounding_box, self.line_endpnts = None, None
    
    def setup_ui(self):
        self.setWindowTitle("GuitarPlay2TAB Annotation GUI")
        self.setGeometry(100, 100, 1100, 720)
        self.central_widget, main_layout = QWidget(), QHBoxLayout()
        self.setCentralWidget(self.central_widget)
        self.central_widget.setLayout(main_layout)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)

        sidebar_layout = QVBoxLayout()
        main_layout.addLayout(sidebar_layout)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(10)

        # ---- Global UI style (professional blue/white theme) ----
        self.setStyleSheet("""
            QMainWindow { background: #f3f6fb; }
            QWidget { color: #0f172a; font-family: "Segoe UI"; font-size: 12px; }

            QLabel#SidebarTitle {
                font-size: 16px;
                font-weight: 700;
                color: #0b2a5b;
                padding: 10px 12px 8px 12px;
            }

            QFrame#SidebarCard {
                background: #ffffff;
                border: 1px solid #d7e3f4;
                border-radius: 14px;
            }

            QPushButton {
                background: #f8fbff;
                border: 1px solid #d7e3f4;
                border-radius: 10px;
                padding: 10px 12px;
                text-align: left;
                font-weight: 600;
                color: #0f172a;
            }
            QPushButton:hover { background: #eef5ff; border-color: #b9d3ff; }
            QPushButton:pressed { background: #dbeafe; border-color: #93c5fd; }
            QPushButton:disabled { color: #94a3b8; background: #f1f5f9; border-color: #e2e8f0; }

            QSlider::groove:horizontal {
                height: 6px;
                background: #e6edf7;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                width: 14px;
                margin: -6px 0;
                border-radius: 7px;
                background: #2563eb;
            }
        """)

        # ---- Sidebar card ----
        sidebar_card = QFrame()
        sidebar_card.setObjectName("SidebarCard")
        sidebar_card.setFixedWidth(260)
        sidebar_layout.addWidget(sidebar_card)

        sidebar_card_layout = QVBoxLayout()
        sidebar_card_layout.setContentsMargins(12, 12, 12, 12)
        sidebar_card_layout.setSpacing(10)
        sidebar_card.setLayout(sidebar_card_layout)

        title = QLabel("工具")
        title.setObjectName("SidebarTitle")
        sidebar_card_layout.addWidget(title)

        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setFrameShadow(QFrame.Shadow.Sunken)
        divider.setStyleSheet("QFrame { border: none; border-top: 1px solid #e6edf7; }")
        sidebar_card_layout.addWidget(divider)

        # ---- Keep ONLY these buttons on the left sidebar ----
        # (Per user request: remove Single Inspect Track, Batch Inspect Track, Batch Delete)
        kept_buttons = [
            ("检测", self.detect_objects),
            ("YOLO检测指板", self.detect_fretboard_with_yolo),
            ("检测手部", self.detect_hand),
            ("YOLO跟踪指板", self.track_fretboard_yolo),
            ("跟踪手部", self.track_hand),
            ("导出标注视频", self.export_annotated_video),
        ]

        for name, func in kept_buttons:
            button = QPushButton(name)
            button.clicked.connect(func)
            sidebar_card_layout.addWidget(button)

        sidebar_card_layout.addStretch()

        video_layout = QVBoxLayout()
        self.video_label = QLabel("Load a video to display frames here")
        main_layout.addLayout(video_layout)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("""
            QLabel {
                background: #ffffff;
                border: 1px solid #d7e3f4;
                border-radius: 14px;
                padding: 8px;
                color: #334155;
            }
        """)
        video_layout.addWidget(self.video_label)

        slider_layout = QHBoxLayout()
        self.frame_number_label = QLabel(f"Frame: {0:03d}")
        self.slider = ColoredSlider(Qt.Orientation.Horizontal)
        # self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self.display_frame)
        
        # Add hand position label
        self.hand_position_label = QLabel("手部位置: -")
        self.hand_position_label.setStyleSheet("""
            QLabel {
                color: #2563eb;
                font-weight: 600;
                padding: 4px 8px;
            }
        """)

        slider_layout.addWidget(self.frame_number_label)
        slider_layout.addWidget(self.slider)
        video_layout.addLayout(slider_layout)
        
        # Add hand position label below slider
        hand_position_layout = QHBoxLayout()
        hand_position_layout.addWidget(self.hand_position_label)
        hand_position_layout.addStretch()
        video_layout.addLayout(hand_position_layout)

        save_load_layout = QHBoxLayout()
        video_layout.addLayout(save_load_layout)
        load_button = QPushButton("加载")
        load_button.clicked.connect(self.load_data)
        save_button = QPushButton("保存")
        save_button.clicked.connect(self.save_data)
        save_load_layout.addWidget(load_button)
        save_load_layout.addWidget(save_button)
        save_load_layout.addStretch()

        self.video_label.mousePressEvent = self.start_draw
        self.video_label.mouseMoveEvent = self.update_draw
        self.video_label.mouseReleaseEvent = self.end_draw

        self.status = self.statusBar()
        self.status.showMessage("Press '1' to draw bounding-box, '2' to draw fretboard boundaries.")

    def save_data(self):
        import pickle
        
        if self.dir is None:
            print("Error: No directory selected. Please load a video first.")
            self.status.showMessage("Error: No directory selected")
            return
        
        if len(self.detected_frames) == 0:
            warning_msg = "Warning: No detection data to save.\n\nPlease perform detection or tracking operations first:\n- Click 'Detect' to detect fretboard and hands\n- Click 'Track Fretboard' to track fretboard\n- Click 'Track hand' to track hands"
            print(warning_msg)
            self.status.showMessage("Warning: No detection data to save. Please detect or track first.")
            # Show a more informative message in the video label
            if self.video_label:
                self.video_label.setText(warning_msg)
            return
        
        # Show statistics about what will be saved
        total_detected = len(self.detected_frames)
        frames_with_fretboard = 0
        frames_with_hands = 0
        for key, result in self.detected_frames.items():
            if isinstance(result, dict):
                if result.get('fretboard') is not None:
                    frames_with_fretboard += 1
                if result.get('hands') is not None:
                    frames_with_hands += 1
            else:
                if result[0] is not None:
                    frames_with_fretboard += 1
                if len(result) > 1 and result[1] is not None:
                    frames_with_hands += 1
        
        print(f"Saving detection data: {total_detected} frames total")
        print(f"  - Frames with fretboard: {frames_with_fretboard}")
        print(f"  - Frames with hands: {frames_with_hands}")
        
        try:
            filename = str(self.dir / 'vision.pickle')
            with open(filename, "wb") as f:
                # 保存检测结果（保持格式兼容性，midi_data 位置设为 None）
                pickle.dump([self.detected_frames, None], f)
            print(f"Pickle file saved to {filename}")
            self.status.showMessage(f"Data saved to {filename}")
        except Exception as e:
            error_msg = f"Error saving pickle file: {e}"
            print(error_msg)
            self.status.showMessage("Error: Failed to save pickle file")
            import traceback
            traceback.print_exc()
            return
        
        # Try to save JSON (may skip if no fretboard data)
        try:
            gui_utils.format_and_store_json(self.detected_frames, self.total_frames, 
                                            self.frame_width, self.frame_height, 
                                            self.dir)
        except Exception as e:
            error_msg = f"Error saving JSON file: {e}"
            print(error_msg)
            print("Note: Pickle file was saved successfully, but JSON export failed.")
            self.status.showMessage("Warning: JSON export failed, but pickle saved")
            import traceback
            traceback.print_exc()
    
    def load_data(self):
        import glob
        import pickle
        
        # First try to select a video file directly
        video_file, _ = QFileDialog.getOpenFileName(
            self, 
            "Select Video File", 
            "", 
            "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm *.m4v);;All Files (*)"
        )
        
        if video_file:
            # User selected a video file directly
            video_path = Path(video_file)
            self.dir = video_path.parent  # Use video file's directory
            print(f"Selected video file: {video_path}")
            print(f"Working directory: {self.dir}")
            
            # Load video directly
            self._load_video_file(str(video_path))
            return
        
        # Fallback: select directory (original behavior)
        dir = QFileDialog.getExistingDirectory(self, "Select Directory")
        if dir == '':
            return
        self.dir = Path(dir)
        print(f"Working on dir: {self.dir}")

        filename = glob.glob(str(self.dir / '*.pickle*'))
        if filename:
            with open(filename[0], 'rb') as f:
                loaded_data = pickle.load(f)
                # 兼容旧格式（包含midi）和新格式（仅视频数据）
                if isinstance(loaded_data, list) and len(loaded_data) >= 1:
                    self.detected_frames = loaded_data[0]
                else:
                    self.detected_frames = loaded_data
            self.slider.colored_marks = {k: QColor("green") for k in self.detected_frames}
        
        # Support multiple video formats (case-insensitive)
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv', '*.wmv', '*.webm', '*.m4v',
                           '*.MP4', '*.AVI', '*.MOV', '*.MKV', '*.FLV', '*.WMV', '*.WEBM', '*.M4V']
        filename = []
        for ext in video_extensions:
            filename = glob.glob(str(self.dir / ext))
            if filename:
                break
        
        # Also try case-insensitive search if no file found
        if not filename:
            import os
            all_files = os.listdir(str(self.dir))
            video_files = [f for f in all_files if any(f.lower().endswith(ext.replace('*', '').lower()) for ext in video_extensions[:8])]
            if video_files:
                filename = [str(self.dir / video_files[0])]
        
        if not filename:
            error_msg = f"Video file not found in directory: {self.dir}\nSupported formats: {', '.join([e.replace('*', '') for e in video_extensions[:8]])}\n\nPlease ensure the video file is in the selected directory."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: Video file not found. Check console for details.")
            return
        
        self._load_video_file(filename[0])
    
    def _load_video_file(self, video_path):
        """Load video file and initialize display"""
        import os
        import shutil
        
        print(f"Loading video file: {video_path}")
        cap = cv2.VideoCapture(video_path)
        
        # Verify video file can be opened
        if not cap.isOpened():
            error_msg = f"Failed to open video file: {video_path}\n\nThe file may be corrupted or in an unsupported format.\nTry converting to MP4 (H.264) format."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: Failed to open video file.")
            cap.release()
            return
        
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.video_fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Verify video properties
        if self.total_frames == 0 or self.video_fps == 0:
            error_msg = f"Invalid video file: {video_path}\n\nUnable to read video properties (frames: {self.total_frames}, fps: {self.video_fps})."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: Invalid video file.")
            cap.release()
            return
        
        print(f"Video loaded successfully: {self.total_frames} frames, {self.frame_width}x{self.frame_height}, {self.video_fps} fps")
        
        # Clear old caches when loading a new video
        # Clear memory cache
        if self.frames_cache is not None:
            self.frames_cache = None
            print("Cleared memory cache")
        
        # Clear detection results for the new video
        self.detected_frames = {}
        self.outlier_frames = []
        self.slider.colored_marks = {}
        
        # Handle video caching/conversion
        if self.is_images_cache:
            # Use in-memory cache
            print("Using in-memory video cache...")
            self.cache_video(cap)
            cap.release()
        else:
            # Convert video to images
            images_dir = str(self.dir / 'images')
            
            # Check if images directory exists and if it matches the current video
            need_reconvert = False
            if os.path.isdir(images_dir):
                # Check if the number of images matches the video frame count
                existing_images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
                if len(existing_images) != self.total_frames:
                    print(f"Existing images count ({len(existing_images)}) doesn't match video frame count ({self.total_frames}), will reconvert...")
                    need_reconvert = True
                else:
                    # Check first frame to verify it's from the same video
                    first_frame_path = str(self.dir / 'images' / '0.jpg')
                    if os.path.exists(first_frame_path):
                        # Read first frame from video and compare with saved image
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, video_frame = cap.read()
                        if ret:
                            saved_frame = cv2.imread(first_frame_path)
                            if saved_frame is None or not np.array_equal(video_frame, saved_frame):
                                print("First frame doesn't match, will reconvert...")
                                need_reconvert = True
                            else:
                                print(f"Images directory exists with {len(existing_images)} files matching the video")
                    else:
                        need_reconvert = True
            else:
                need_reconvert = True
            
            if need_reconvert:
                # Remove old images directory if it exists
                if os.path.isdir(images_dir):
                    print(f"Removing old images directory: {images_dir}")
                    shutil.rmtree(images_dir)
                
                # Create new images directory
                print(f"Creating images directory: {images_dir}")
                os.mkdir(images_dir)
                
                # Convert video to images
                print("Converting video to images (this may take a while)...")
                self.convert_video_to_images(cap)
            else:
                cap.release()
        
        # Setup UI
        self.slider.setMaximum(self.total_frames - 1)
        self.slider.setEnabled(True)
        self.slider.setValue(0)
        
        # Display first frame
        print("Displaying first frame...")
        self.display_frame(0)
    
    def cache_video(self, cap):
        self.frames_cache = []
        for i in tqdm(range(self.total_frames)):
            success, frame = cap.read()
            if not success:
                return
            self.frames_cache.append(frame)
        cap.release()

    def convert_video_to_images(self, cap):
        for i in tqdm(range(self.total_frames)):
            success, frame = cap.read()
            if not success:
                return
            cv2.imwrite(str(self.dir / 'images' / f'{i}.jpg'), frame)
        cap.release()
    
    def read_frame(self, frame_number):
        if self.is_images_cache:
            if frame_number in self.frames_cache:
                frame = self.frames_cache[frame_number]
            else:
                return None
        else:
            img_path = self.dir / 'images' / f'{frame_number}.jpg'
            if not img_path.exists():
                return None
            frame = cv2.imread(str(img_path))
            if frame is None:
                return None
        return frame

    def display_frame(self, frame_number):
        if self.dir is None:
            return
        self.current_frame = self.read_frame(frame_number)
        
        # Check if frame was successfully loaded
        if self.current_frame is None:
            error_msg = f"Failed to load frame {frame_number}.\n\nPlease ensure:\n1. Video file is valid\n2. Images directory exists and contains frame images\n3. Video cache is properly initialized"
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage(f"Error: Failed to load frame {frame_number}")
            return

        display_frame = self.current_frame.copy()
        if len(self.detected_frames) > 0 and frame_number in self.detected_frames:
            # Handle both tuple format (old) and dict format (new)
            result = self.detected_frames[frame_number]
            if isinstance(result, dict):
                fretboard = result.get('fretboard')
                hands = result.get('hands')
            else:
                fretboard = result[0] if len(result) > 0 else None
                hands = result[1] if len(result) > 1 else None
            
            if fretboard is not None:
                visualize.draw_fretboard(display_frame, fretboard)
            if hands is not None:
                visualize.draw_hands(display_frame, hands)
        
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        self.resized_frame, self.display_factor = gui_utils.resize_with_aspect(frame_rgb, self.max_display_size)

        q_image = QImage(self.resized_frame.data, self.resized_frame.shape[1], 
                        self.resized_frame.shape[0], self.resized_frame.strides[0], 
                        QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        # If drawing mode is enabled and bounding_box exists, draw it
        if self.drawing_enabled and self.drawing_mode == 'bb' and self.bounding_box is not None:
            painter = QPainter(pixmap)
            # 蓝白色调：使用蓝色 (#2563eb)
            painter.setPen(QPen(QColor(37, 99, 235), 2))
            (start, end) = self.bounding_box
            x, y = int(min(start[0], end[0])), int(min(start[1], end[1]))
            w, h = int(abs(end[0] - start[0])), int(abs(end[1] - start[1]))
            painter.drawRect(QRect(x, y, w, h))
            painter.end()
        
        self.video_label.setPixmap(pixmap)

        self.frame_number_label.setText(f"Frame: {frame_number:03d}")
        
        # Update hand position label
        self.update_hand_position_label(frame_number)

    def update_hand_position_label(self, frame_number):
        """Update the hand position label based on detected fretboard and hands.
        Shows position for each of the 4 fingers (index, middle, ring, pinky)."""
        if frame_number not in self.detected_frames:
            self.hand_position_label.setText("手部位置: -")
            return
        
        # Get fretboard and hands from detected_frames
        result = self.detected_frames[frame_number]
        if isinstance(result, dict):
            fretboard = result.get('fretboard')
            hands = result.get('hands')
        else:
            fretboard = result[0] if len(result) > 0 else None
            hands = result[1] if len(result) > 1 else None
        
        # Check if we have both fretboard and hands
        if fretboard is None or hands is None or len(hands) == 0:
            self.hand_position_label.setText("手部位置: -")
            return
        
        # Check if zone detection is available
        if not ZONE_DETECTION_AVAILABLE:
            self.hand_position_label.setText("手部位置: (zone检测不可用)")
            return
        
        try:
            # Generate fret zones from fretboard
            zone_generator = FretZoneGenerator(num_zones=12)
            image_shape = self.current_frame.shape[:2] if self.current_frame is not None else (480, 640)
            
            # Try formula-based zones first (more reliable)
            zones = zone_generator.generate_zones_by_formula(fretboard, num_zones=12)
            
            # If formula-based fails, try frets-based
            if len(zones) == 0:
                zones = zone_generator.generate_zones_from_frets(fretboard, image_shape)
            
            if len(zones) == 0:
                self.hand_position_label.setText("手部位置: (无法生成zones)")
                return
            
            # MediaPipe hand landmarks: 21 points
            # Finger tip indices:
            # - Index finger (食指): 8
            # - Middle finger (中指): 12
            # - Ring finger (无名指): 16
            # - Pinky (小指): 20
            # Also use finger PIP (proximal interphalangeal) joints for better accuracy:
            # - Index PIP: 6
            # - Middle PIP: 10
            # - Ring PIP: 14
            # - Pinky PIP: 18
            finger_tip_indices = {
                '食指': 8,
                '中指': 12,
                '无名指': 16,
                '小指': 20
            }
            
            # Finger PIP joints (for voting)
            finger_pip_indices = {
                '食指': 6,
                '中指': 10,
                '无名指': 14,
                '小指': 18
            }
            
            finger_positions = []
            hand_keypoints = hands[0]  # Get first hand
            
            if hand_keypoints.shape[0] < 21:
                self.hand_position_label.setText(f"手部位置: (关键点不足: {hand_keypoints.shape[0]}/21)")
                return
            
            # Helper function to calculate zone score for a point
            def calculate_zone_score(point, zone):
                """Calculate weighted score for a point matching a zone."""
                zone_bbox = zone.get('bbox', [])
                if len(zone_bbox) != 4:
                    return -float('inf')
                
                x1, y1, x2, y2 = zone_bbox
                zone_center = zone.get('center', ((x1+x2)//2, (y1+y2)//2))
                zone_width = x2 - x1
                zone_height = y2 - y1
                
                if zone_width <= 0 or zone_height <= 0:
                    return -float('inf')
                
                score = 0.0
                
                # Factor 1: Check if point is inside zone (high weight)
                is_inside = (x1 <= point[0] <= x2 and y1 <= point[1] <= y2)
                if is_inside:
                    score += 100.0  # Base score for being inside
                    
                    # Factor 2: Distance to center (closer = higher score)
                    dist_to_center = np.sqrt((point[0] - zone_center[0])**2 + 
                                            (point[1] - zone_center[1])**2)
                    max_dist = np.sqrt(zone_width**2 + zone_height**2) / 2
                    if max_dist > 0:
                        center_score = (1.0 - min(dist_to_center / max_dist, 1.0)) * 50.0
                        score += center_score
                    
                    # Factor 3: Distance to boundaries (farther from boundary = higher score)
                    dist_to_left = point[0] - x1
                    dist_to_right = x2 - point[0]
                    dist_to_top = point[1] - y1
                    dist_to_bottom = y2 - point[1]
                    
                    min_boundary_dist = min(dist_to_left, dist_to_right, dist_to_top, dist_to_bottom)
                    boundary_threshold = min(zone_width, zone_height) * 0.1  # 10% of zone size
                    if min_boundary_dist < boundary_threshold:
                        # Near boundary: reduce score
                        boundary_penalty = (1.0 - min_boundary_dist / boundary_threshold) * 20.0
                        score -= boundary_penalty
                    else:
                        # Far from boundary: bonus
                        score += 10.0
                else:
                    # Factor 4: If outside, use distance-based scoring (lower weight)
                    clamped_x = max(x1, min(point[0], x2))
                    clamped_y = max(y1, min(point[1], y2))
                    dist_to_zone = np.sqrt((point[0] - clamped_x)**2 + 
                                          (point[1] - clamped_y)**2)
                    
                    max_dist = np.sqrt(zone_width**2 + zone_height**2)
                    if max_dist > 0:
                        distance_score = (1.0 - min(dist_to_zone / max_dist, 1.0)) * 30.0
                        score += distance_score
                
                return score
            
            # Get finger tip positions and map to zones (with voting from PIP joints)
            for finger_name, tip_idx in finger_tip_indices.items():
                if tip_idx >= hand_keypoints.shape[0]:
                    continue
                
                tip_point = hand_keypoints[tip_idx]  # [x, y] - USE ONLY TIP POINT
                
                # Use voting: tip point (weight 1.0) + PIP joint (weight 0.5) for initial zone selection
                zone_scores = {}
                pip_idx = finger_pip_indices.get(finger_name, None)
                
                # Score from tip point (primary)
                for zone in zones:
                    score = calculate_zone_score(tip_point, zone)
                    zone_id = zone.get('id', -1)
                    if zone_id not in zone_scores:
                        zone_scores[zone_id] = 0.0
                    zone_scores[zone_id] += score * 1.0  # Tip has full weight
                
                # Score from PIP joint (if available) - for stability, but boundary check uses only tip
                if pip_idx is not None and pip_idx < hand_keypoints.shape[0]:
                    pip_point = hand_keypoints[pip_idx]
                    for zone in zones:
                        score = calculate_zone_score(pip_point, zone)
                        zone_id = zone.get('id', -1)
                        if zone_id not in zone_scores:
                            zone_scores[zone_id] = 0.0
                        zone_scores[zone_id] += score * 0.5  # PIP has half weight
                
                # Find best zone based on scoring
                best_zone_id = max(zone_scores.items(), key=lambda x: x[1])[0] if zone_scores else None
                best_score = zone_scores.get(best_zone_id, -float('inf')) if best_zone_id is not None else -float('inf')
                
                if best_zone_id is not None:
                    best_zone = next((z for z in zones if z.get('id') == best_zone_id), None)
                    
                    if best_zone is not None:
                        # Get fret number directly from zone
                        fret_num = best_zone.get('fret_num', None)
                        if fret_num is None:
                            # Fallback: calculate from zone_id (reversed)
                            fret_num = len(zones) - best_zone_id
                        
                        # IMPORTANT: Guitar rule - Use ONLY finger TIP point for boundary detection
                        # Rule: "Fingers close to fret wire should be on lower fret"
                        # "Lower fret" = smaller fret_num (e.g., 3 < 4, so 3 is lower)
                        confidence_indicator = ""
                        zone_bbox = best_zone.get('bbox', [])
                        if len(zone_bbox) == 4:
                            x1, y1, x2, y2 = zone_bbox
                            # Calculate distances from finger TIP (not PIP) to zone boundaries
                            dist_to_left = tip_point[0] - x1
                            dist_to_right = x2 - tip_point[0]
                            min_boundary_dist = min(dist_to_left, dist_to_right)
                            boundary_threshold = (x2 - x1) * 0.15  # 15% of zone width
                            
                            # Apply guitar rule: if tip is near boundary, choose lower fret
                            if min_boundary_dist < boundary_threshold:
                                # Determine which boundary is closer (left or right)
                                is_near_left = dist_to_left < dist_to_right
                                neighbor_zone_id = (best_zone_id - 1) if is_near_left else (best_zone_id + 1)
                                
                                if 0 <= neighbor_zone_id < len(zones):
                                    neighbor_zone = next((z for z in zones if z.get('id') == neighbor_zone_id), None)
                                    if neighbor_zone is not None:
                                        neighbor_fret_num = neighbor_zone.get('fret_num', None)
                                        if neighbor_fret_num is not None:
                                            # ALWAYS choose the smaller fret_num (lower fret)
                                            # This implements: "靠近品格线的手指一般会被认为是低级品格"
                                            lower_fret_num = min(int(fret_num), int(neighbor_fret_num))
                                            if lower_fret_num != fret_num:
                                                print(
                                                    f"[Guitar Rule] {finger_name} TIP near {'left' if is_near_left else 'right'} boundary "
                                                    f"(dist: {min_boundary_dist:.1f} < {boundary_threshold:.1f}), "
                                                    f"choose lower fret: {fret_num} -> {lower_fret_num} "
                                                    f"(neighbor zone {neighbor_zone_id} has fret {neighbor_fret_num})"
                                                )
                                                fret_num = lower_fret_num
                                                confidence_indicator = "?"
                            
                            # Check if score is low (might indicate uncertainty)
                            if min_boundary_dist < boundary_threshold or best_score < 50.0:
                                if not confidence_indicator:  # Only add if not already set
                                    confidence_indicator = "?"
                        
                        finger_positions.append(f"{finger_name}:{fret_num}品{confidence_indicator}")
                        
                        # Debug output
                        print(f"[Finger Position] {finger_name} tip at ({tip_point[0]:.0f}, {tip_point[1]:.0f}) -> Zone {best_zone_id} -> Fret {fret_num} (score: {best_score:.1f})")
            
            # Format display text
            if len(finger_positions) > 0:
                position_text = " | ".join(finger_positions)
                self.hand_position_label.setText(f"手部位置: {position_text}")
                
                # Update status bar with summary
                # Parse fret numbers, removing '?' confidence indicator
                fret_nums = []
                for p in finger_positions:
                    try:
                        # Extract fret number: "食指:5品?" -> "5"
                        fret_str = p.split(':')[1].replace('品', '').rstrip('?')
                        fret_nums.append(int(fret_str))
                    except (ValueError, IndexError):
                        continue  # Skip invalid entries
                
                if fret_nums:
                    avg_fret = int(np.mean(fret_nums))
                    self.status.showMessage(f"手指位置: {', '.join([p.split(':')[1] for p in finger_positions])}")
            else:
                self.hand_position_label.setText("手部位置: 未检测到手指")
                
        except Exception as e:
            print(f"Error calculating hand position: {e}")
            import traceback
            traceback.print_exc()
            self.hand_position_label.setText(f"手部位置: (错误: {str(e)[:30]})")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_1:
            self.drawing_enabled = True
            self.drawing_mode = 'bb'
            self.bounding_box = None
        
        if event.key() == Qt.Key.Key_2:
            self.drawing_enabled = True
            self.drawing_mode = 'lines'
            self.fretboard_boundaries = []
        
        if event.key() == Qt.Key.Key_3:
            self.drawing_enabled = True
            self.drawing_mode = 'boundary_redraw'
        
        if event.key() == Qt.Key.Key_F:
            self.drawing_enabled = True
            self.drawing_mode = 'frets'
            self.frets = []

        if event.key() == Qt.Key.Key_Q:
            current_frame = self.slider.value()
            self.slider.setValue(current_frame-1)
        
        if event.key() == Qt.Key.Key_E:
            current_frame = self.slider.value()
            self.slider.setValue(current_frame+1)

        if event.key() == Qt.Key.Key_A:
            if len(self.outlier_frames) == 0:
                return
            current_frame = self.slider.value()
            smaller_outlier_frames = sorted(i for i in self.outlier_frames if i < current_frame)
            if len(smaller_outlier_frames) == 0:
                return
            self.slider.setValue(smaller_outlier_frames[-1])

        if event.key() == Qt.Key.Key_D:
            if len(self.outlier_frames) == 0:
                return
            current_frame = self.slider.value()
            greater_outlier_frames = sorted(i for i in self.outlier_frames if i > current_frame)
            if len(greater_outlier_frames) == 0:
                return
            self.slider.setValue(greater_outlier_frames[0])
        
        if event.key() == Qt.Key.Key_B:
            current_frame = self.slider.value()
            self.detected_frames.pop(current_frame, None)
            self.display_frame(current_frame)
        
        if event.key() == Qt.Key.Key_N:
            current_frame = self.slider.value()
            if current_frame not in self.detected_frames:
                return
            self.detected_frames[current_frame] = (self.detected_frames[current_frame][0], None)
            self.display_frame(current_frame)
        
        # 按 C 键清除手部区域框，以便在整个图像上检测
        if event.key() == Qt.Key.Key_C:
            if self.final_box is not None:
                self.final_box = None
                print("Hand bounding box cleared. Detection will use full frame.")
                self.status.showMessage("Hand bounding box cleared")
            else:
                print("No hand bounding box to clear.")
                self.status.showMessage("No hand bounding box set")
        
        if event.key() == Qt.Key.Key_Return:
            if self.drawing_mode == 'bb':
                if self.bounding_box is None:
                    print("Please draw a bounding box first before pressing Enter.")
                    self.status.showMessage("Please draw a bounding box first")
                    return
                (start, end) = self.bounding_box
                x, y = min(start[0], end[0]), min(start[1], end[1])
                w, h = abs(end[0] - start[0]), abs(end[1] - start[1])
                original_box = (int(x / self.display_factor), int(y / self.display_factor), 
                                int(w / self.display_factor), int(h / self.display_factor))
                self.final_box = original_box
                self.drawing_enabled = False
            
            if self.drawing_mode == 'lines':
                if self.line_endpnts is None:
                    print("Please draw a line first before pressing Enter.")
                    self.status.showMessage("Please draw a line first")
                    return
                if len(self.fretboard_boundaries) == 0:
                    (start, end) = self.line_endpnts
                    self.fretboard_boundaries.append([start[0] / self.display_factor, start[1] / self.display_factor, \
                                                      end[0] / self.display_factor, end[1] / self.display_factor])
                elif len(self.fretboard_boundaries) == 1:
                    (start, end) = self.line_endpnts
                    self.fretboard_boundaries.append([start[0] / self.display_factor, start[1] / self.display_factor, \
                                                      end[0] / self.display_factor, end[1] / self.display_factor])
                    self.drawing_enabled = False

            if self.drawing_mode == 'frets':
                if self.line_endpnts is None:
                    print("Please draw a fret line first before pressing Enter.")
                    self.status.showMessage("Please draw a fret line first")
                    return
                (start, end) = self.line_endpnts
                self.frets.append([start[0] / self.display_factor, start[1] / self.display_factor, \
                                   end[0] / self.display_factor, end[1] / self.display_factor])

            if self.drawing_mode == 'boundary_redraw':
                if self.line_endpnts is None:
                    print("Please draw a boundary line first before pressing Enter.")
                    self.status.showMessage("Please draw a boundary line first")
                    return
                (start, end) = self.line_endpnts
                lineP_redraw = np.array([start[0] / self.display_factor, start[1] / self.display_factor, \
                                        end[0] / self.display_factor, end[1] / self.display_factor])
                current_frame = self.slider.value()
                utils.linesP_to_houghlines(lineP_redraw.reshape((-1, 1, 4)))
                if utils.lineP_line_dist(lineP_redraw, self.detected_frames[current_frame][0].strings[0]) < \
                utils.lineP_line_dist(lineP_redraw, self.detected_frames[current_frame][0].strings[-1]):
                    self.detected_frames[current_frame][0].strings[0] = utils.linesP_to_houghlines(lineP_redraw.reshape((-1, 1, 4)))[0]
                else:
                    self.detected_frames[current_frame][0].strings[-1] = utils.linesP_to_houghlines(lineP_redraw.reshape((-1, 1, 4)))[0]
                
                self.display_frame(current_frame)

    def start_draw(self, event):
        # 只有左键点击且启用绘制模式时才开始绘制
        if self.drawing_enabled and event.button() == Qt.MouseButton.LeftButton:
            if self.drawing_mode == 'bb' and self.resized_frame is None:
                # 如果resized_frame未设置，先显示当前帧
                current_frame = self.slider.value()
                self.display_frame(current_frame)
            self.drawing = True
            self.start_pos = (event.position().x(), event.position().y())
            print(f"Started drawing at position: {self.start_pos}")
        
        if event.button() == Qt.MouseButton.RightButton:
            current_frame = self.slider.value()
            if current_frame not in self.detected_frames:
                return
            resize_mat = np.eye(3)
            resize_mat[0, 0] = self.display_factor
            resize_mat[1, 1] = self.display_factor
            resized_frets = utils.transform_houghlines(self.detected_frames[current_frame][0].frets, np.linalg.inv(resize_mat))
            dist_to_frets = np.abs(resized_frets[:, 0] - event.position().x()*np.cos(resized_frets[:, 1]) - event.position().y()*np.sin(resized_frets[:, 1]))
            fret_ind = np.argmin(dist_to_frets)
            if dist_to_frets[fret_ind] < 10:
                self.detected_frames[current_frame][0].frets[fret_ind, :]
                self.detected_frames[current_frame][0].frets = np.delete(self.detected_frames[current_frame][0].frets, fret_ind, 0)
                oriented_bb = utils.oriented_bb_from_frets_strings(self.detected_frames[current_frame][0].frets, self.detected_frames[current_frame][0].strings)
                oriented_bb = (oriented_bb[0], (oriented_bb[1][0] + 50, oriented_bb[1][1] + 100), oriented_bb[2])
                self.detected_frames[current_frame][0].oriented_bb = oriented_bb

    def update_draw(self, event):
        if self.drawing:
            self.end_pos = (event.position().x(), event.position().y())

            if self.drawing_mode == 'bb':
                self.bounding_box = (self.start_pos, self.end_pos)
                self.draw_bounding_box()
            elif self.drawing_mode == 'lines' or self.drawing_mode == 'frets' or self.drawing_mode == 'boundary_redraw':
                self.line_endpnts = (self.start_pos, self.end_pos)
                self.draw_line()

    def end_draw(self, event):
        if self.drawing:
            self.drawing = False
            self.end_pos = (event.position().x(), event.position().y())

            if self.drawing_mode == 'bb':
                self.bounding_box = (self.start_pos, self.end_pos)
                self.draw_bounding_box()
            elif self.drawing_mode == 'lines' or self.drawing_mode == 'frets' or self.drawing_mode == 'boundary_redraw':
                self.line_endpnts = (self.start_pos, self.end_pos)
                self.draw_line()

    def draw_bounding_box(self):
        if self.resized_frame is None:
            # Try to get current frame if resized_frame is not set
            current_frame = self.slider.value()
            self.display_frame(current_frame)
            if self.resized_frame is None:
                return
        
        if self.bounding_box is None:
            return

        frame_copy = self.resized_frame.copy()
        q_image = QImage(frame_copy.data, frame_copy.shape[1], frame_copy.shape[0], frame_copy.strides[0], QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        painter = QPainter(pixmap)
        # 蓝白色调：使用蓝色 (#2563eb)
        painter.setPen(QPen(QColor(37, 99, 235), 2))
        
        (start, end) = self.bounding_box
        x, y = int(min(start[0], end[0])), int(min(start[1], end[1]))
        w, h = int(abs(end[0] - start[0])), int(abs(end[1] - start[1]))
        painter.drawRect(QRect(x, y, w, h))
        
        painter.end()
        self.video_label.setPixmap(pixmap)

    def draw_line(self):
        if self.resized_frame is None:
            return
        
        if self.line_endpnts is None:
            return
        
        frame_copy = self.resized_frame.copy()
        q_image = QImage(frame_copy.data, frame_copy.shape[1], frame_copy.shape[0], frame_copy.strides[0], QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        
        painter = QPainter(pixmap)
        # 蓝白色调：使用浅蓝色 (#60a5fa)
        painter.setPen(QPen(QColor(96, 165, 250), 2))
        painter.drawLine(int(self.line_endpnts[0][0]), int(self.line_endpnts[0][1]), int(self.line_endpnts[1][0]), int(self.line_endpnts[1][1]))
        if len(self.fretboard_boundaries) > 0:
            for line in self.fretboard_boundaries:
                painter.drawLine(int(line[0] * self.display_factor), int(line[1] * self.display_factor), 
                                int(line[2] * self.display_factor), int(line[3] * self.display_factor))
        if len(self.frets) > 0:
            for line in self.frets:
                painter.drawLine(int(line[0] * self.display_factor), int(line[1] * self.display_factor), 
                                int(line[2] * self.display_factor), int(line[3] * self.display_factor))
        painter.end()
        self.video_label.setPixmap(pixmap)
    
    # -------------------------------------------------------------------------
    # Implementation for the buttons
    def detect_objects(self):
        if self.current_frame is None:
            return
        if self.final_box:
            status, fretboard = self.detector.detect(self.current_frame, bb=self.final_box, is_visualize=False)
        elif len(self.frets) > 0:
            if len(self.fretboard_boundaries) == 0:
                current_frame = self.slider.value()
                if current_frame in self.detected_frames:
                    frets = utils.linesP_to_houghlines(np.expand_dims(np.array(self.frets), axis=1))
                    concat_frets = np.vstack((frets, self.detected_frames[current_frame][0].frets))
                    concat_frets = concat_frets[np.argsort(concat_frets[:, 0])[::-1]]
                    oriented_bb = utils.oriented_bb_from_frets_strings(concat_frets, self.detected_frames[current_frame][0].strings)
                    oriented_bb = (oriented_bb[0], (oriented_bb[1][0] + 50, oriented_bb[1][1] + 100), oriented_bb[2])
                    fretboard = Fretboard(concat_frets, self.detected_frames[current_frame][0].strings, oriented_bb)
                    status = DetectorStatus.success
                else:
                    return
            else:
                frets = utils.linesP_to_houghlines(np.expand_dims(np.array(self.frets), axis=1))
                strings = utils.linesP_to_houghlines(np.expand_dims(np.array(self.fretboard_boundaries), axis=1))
                oriented_bb = utils.oriented_bb_from_frets_strings(frets, strings)
                oriented_bb = (oriented_bb[0], (oriented_bb[1][0] + 50, oriented_bb[1][1] + 100), oriented_bb[2])
                fretboard = Fretboard(frets, strings, oriented_bb)
                status = DetectorStatus.success
        elif len(self.fretboard_boundaries) == 2:
            print(f"Detecting with user-defined fretboard_boundaries: {self.fretboard_boundaries}")
            status, fretboard = self.detector.detect(self.current_frame, fretboard_boundaries=self.fretboard_boundaries, is_visualize=False)
        else:
            status, fretboard = self.detector.detect(self.current_frame, is_visualize=False)
        print(status)
        if fretboard is not None:
            hands = self.hand_detector.detect(self.current_frame, fretboard=fretboard)
            current_frame = self.slider.value()
            if hands is not None:
                self.detected_frames[current_frame] = (fretboard, hands)
            else:
                self.detected_frames[current_frame] = (fretboard, None)
            self.slider.set_colored_marks(current_frame, QColor("green"))
            self.display_frame(current_frame)

    def detect_hand(self):
        if self.current_frame is None:
            error_msg = "Please load a video first."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: No video loaded")
            return
        
        # 如果没有设置final_box，启用绘制模式让用户先画框
        if self.final_box is None:
            self.drawing_enabled = True
            self.drawing_mode = 'bb'
            self.bounding_box = None
            # 确保当前帧已显示，以便用户可以画框
            current_frame = self.slider.value()
            self.display_frame(current_frame)
            info_msg = "Please draw a bounding box for hand region on the video, then press Enter to confirm, or click 'Detect hand' again to detect in full frame."
            print(info_msg)
            self.status.showMessage("Draw bounding box for hand region on the video, then press Enter")
            return
        
        # 如果已经设置了final_box，直接检测
        hands = self.hand_detector.detect(self.current_frame, bb=self.final_box)
        current_frame = self.slider.value()
        if current_frame in self.detected_frames:
            tmp = self.detected_frames[current_frame]
            if hands is not None:
                self.detected_frames[current_frame] = (tmp[0], hands)
        else:
            if hands is not None:
                self.detected_frames[current_frame] = (None, hands)
        self.display_frame(current_frame)

    def detect_fretboard_with_yolo(self):
        if self.current_frame is None:
            return
        if self.yolo_model is None:
            try:
                from ultralytics import YOLO
            except ImportError:
                error_msg = "ultralytics module not found.\n\nPlease install it with: pip install ultralytics\n\nThis feature requires YOLO model weights (last.pt) to work."
                print(error_msg)
                self.video_label.setText(error_msg)
                self.status.showMessage("Error: ultralytics module not installed")
                return
            
            # Try to find model file in common locations
            model_path = None
            possible_paths = [
                "last.pt",
                "hand.pt",
                str(Path(__file__).parent.parent.parent / "last.pt"),
                str(Path(__file__).parent.parent.parent / "hand.pt"),
                "D:\\GitHub\\GuitarPlay2Tab\\GuitarPlay2Tab\\runs\\pose\\train\\weights\\last.pt"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                error_msg = "YOLO model file (last.pt) not found.\n\nPlease ensure the model file is in one of these locations:\n" + "\n".join(possible_paths[:4])
                print(error_msg)
                self.video_label.setText(error_msg)
                self.status.showMessage("Error: YOLO model file not found")
                return
            
            print(f"Loading YOLO model from: {model_path}")
            self.yolo_model = YOLO(model_path)
        results = self.yolo_model.predict(source=self.current_frame, show=False, save=False)
        
        # Check if any detections were made
        if len(results) == 0 or results[0].keypoints is None or len(results[0].keypoints.data) == 0:
            error_msg = "No fretboard detected in current frame.\n\nTry:\n1. Adjust the frame using the slider\n2. Ensure the fretboard is clearly visible\n3. Check if the YOLO model is appropriate for this video"
            print("Warning: No detections found in current frame")
            self.video_label.setText(error_msg)
            self.status.showMessage("Warning: No fretboard detected")
            return
        
        kps = results[0].keypoints.to('cpu').data.numpy()[0]
        
        # Additional check for keypoints validity
        if kps.shape[0] == 0:
            error_msg = "Invalid keypoints detected.\n\nThe YOLO model may not be detecting the fretboard correctly."
            print("Warning: Empty keypoints array")
            self.video_label.setText(error_msg)
            self.status.showMessage("Warning: Invalid keypoints")
            return
        
        fretboard = utils.fretboard_from_yolo(kps)
        current_frame = self.slider.value()
        if current_frame in self.detected_frames:
            hands = self.detected_frames[current_frame][1]
        else:
            hands = None
        self.detected_frames[current_frame] = (fretboard, hands)
        self.display_frame(current_frame)

    def track_fretboard_(self):
        # Check if video is loaded
        if self.total_frames is None or self.video_fps is None:
            error_msg = "Please load a video first before tracking fretboard."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: Video not loaded")
            return
        
        # Check if current frame has detection result
        begin_frame = self.slider.value()
        if begin_frame not in self.detected_frames:
            error_msg = f"Please detect fretboard at frame {begin_frame} first before tracking."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: No detection result at current frame")
            return
        
        frame = self.read_frame(begin_frame)
        
        # Handle both tuple format (old) and dict format (new)
        detection_result = self.detected_frames[begin_frame]
        if isinstance(detection_result, dict):
            detection_result = (detection_result.get('fretboard'), detection_result.get('hands'))
        elif not isinstance(detection_result, tuple):
            detection_result = (detection_result, None)
        
        self.tracker.create_template(frame, detection_result)

        text, okPressed = QInputDialog.getText(self, "Get Text", "Enter end frame:")
        if okPressed and text.strip():
            try:
                end_frame = int(text.strip())
            except ValueError:
                print(f"Invalid frame number: '{text}', using default: {self.total_frames}")
                end_frame = self.total_frames
        else:
            end_frame = self.total_frames
        
        # begin_frame = max(list(self.detected_frames.keys()))+1
        begin_frame = begin_frame + 1
        
        self.track_flag = True
        try:
            # from cProfile import Profile
            # import pstats
            # with Profile() as profile:
                # while self.track_flag:
            for i in tqdm(range(begin_frame, end_frame)):
                frame = self.read_frame(i)

                # Get previous frame's fretboard (handle both formats)
                if i-1 not in self.detected_frames:
                    print(f"Warning: Frame {i-1} not found in detected_frames, skipping tracking")
                    break
                
                prev_result = self.detected_frames[i-1]
                if isinstance(prev_result, dict):
                    prev_fretboard = prev_result.get('fretboard')
                else:
                    prev_fretboard = prev_result[0] if len(prev_result) > 0 else None
                
                if prev_fretboard is None:
                    print(f"Warning: No fretboard at frame {i-1}, skipping tracking")
                    break
                
                self.track_flag, fretboard = self.tracker.track(frame, prev_fretboard, is_visualize=False)
                if self.track_flag:
                    # Get hands if already detected
                    if i in self.detected_frames:
                        curr_result = self.detected_frames[i]
                        if isinstance(curr_result, dict):
                            hands = curr_result.get('hands')
                        else:
                            hands = curr_result[1] if len(curr_result) > 1 else None
                    else:
                        hands = None
                    result = (fretboard, hands)
                else:
                    break
                self.detected_frames[i] = result
                self.slider.setValue(begin_frame)
                self.slider.set_colored_marks(i, QColor("green"))
            # results = pstats.Stats(profile)
            # results.sort_stats(pstats.SortKey.TIME)
            # results.dump_stats('results.prof')
        except Exception as e:
            print(e)

    def track_fretboard(self):
        if len(self.detected_frames) == 0:
            return
        # self.worker = Worker(self.track_objects_) # Any other args, kwargs are passed to the run function
        # self.threadpool.start(self.worker)
        self.track_fretboard_()
    
    def track_fretboard_yolo_(self):
        if self.yolo_model is None:
            try:
                from ultralytics import YOLO
            except ImportError:
                error_msg = "ultralytics module not found.\n\nPlease install it with: pip install ultralytics\n\nThis feature requires YOLO model weights (last.pt) to work."
                print(error_msg)
                self.video_label.setText(error_msg)
                self.status.showMessage("Error: ultralytics module not installed")
                return
            
            # Try to find model file in common locations
            model_path = None
            possible_paths = [
                "last.pt",
                "hand.pt",
                str(Path(__file__).parent.parent.parent / "last.pt"),
                str(Path(__file__).parent.parent.parent / "hand.pt"),
                "D:\\GitHub\\GuitarPlay2Tab\\GuitarPlay2Tab\\runs\\pose\\train\\weights\\last.pt"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                error_msg = "YOLO model file (last.pt) not found.\n\nPlease ensure the model file is in one of these locations:\n" + "\n".join(possible_paths[:4])
                print(error_msg)
                self.video_label.setText(error_msg)
                self.status.showMessage("Error: YOLO model file not found")
                return
            
            print(f"Loading YOLO model from: {model_path}")
            self.yolo_model = YOLO(model_path)
        self.track_flag = True
        try:
            begin_frame = self.slider.value() + 1
            text, okPressed = QInputDialog.getText(self, "Get Text", "Enter end frame:")
            if okPressed and text.strip():
                try:
                    end_frame = int(text.strip())
                except ValueError:
                    print(f"Invalid frame number: '{text}', using default: {self.total_frames}")
                    end_frame = self.total_frames
            else:
                end_frame = self.total_frames
            for i in tqdm(range(begin_frame, end_frame)):
                frame = self.read_frame(i)
                results = self.yolo_model.predict(source=frame, show=False, save=False, verbose=False)
                
                # Check if any detections were made
                if len(results) == 0 or results[0].keypoints is None or len(results[0].keypoints.data) == 0:
                    print(f"Warning: No detections found in frame {i}, skipping...")
                    continue
                
                kps = results[0].keypoints.to('cpu').data.numpy()[0]
                
                # Additional check for keypoints validity
                if kps.shape[0] == 0:
                    print(f"Warning: Invalid keypoints in frame {i}, skipping...")
                    continue
                
                fretboard = utils.fretboard_from_yolo(kps)
                self.detected_frames[i] = (fretboard, None)
        except Exception as e:
            print(e)

    def track_fretboard_yolo(self):
        self.track_fretboard_yolo_()
    
    def track_hand_(self):
        # Check if video is loaded
        if self.total_frames is None or self.video_fps is None:
            error_msg = "Please load a video first before tracking hands."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: Video not loaded")
            return
        
        # Reset tracker at the start of a new tracking sequence
        if hasattr(self.hand_detector, 'reset_tracker'):
            self.hand_detector.reset_tracker()
            print("Tracker reset for new tracking sequence")
        
        try:
            begin_frame = self.slider.value() + 1
            text, okPressed = QInputDialog.getText(self, "Get Text", "Enter end frame:")
            if okPressed and text.strip():
                try:
                    end_frame = int(text.strip())
                except ValueError:
                    print(f"Invalid frame number: '{text}', using default: {self.total_frames}")
                    end_frame = self.total_frames
            else:
                end_frame = self.total_frames
            failed_frames = []
            for i in tqdm(range(begin_frame, end_frame)):
                try:
                    frame = self.read_frame(i)
                    if frame is None:
                        print(f"Warning: Failed to read frame {i}, skipping...")
                        failed_frames.append(i)
                        continue
                    
                    if self.final_box is not None:
                        hands = self.hand_detector.detect(frame, bb=self.final_box)
                    else:
                        if i-1 not in self.detected_frames:
                            hands = self.hand_detector.detect(frame)
                        else:
                            # Handle both tuple format (old) and dict format (new)
                            prev_result = self.detected_frames[i-1]
                            if isinstance(prev_result, dict):
                                prev_hands = prev_result.get('hands')
                            else:
                                prev_hands = prev_result[1] if len(prev_result) > 1 else None
                            
                            if prev_hands is None:
                                if i not in self.detected_frames:
                                    hands = self.hand_detector.detect(frame)
                                else:
                                    # Handle both tuple format (old) and dict format (new)
                                    curr_result = self.detected_frames[i]
                                    if isinstance(curr_result, dict):
                                        now_fretboard = curr_result.get('fretboard')
                                    else:
                                        now_fretboard = curr_result[0] if len(curr_result) > 0 else None
                                    
                                    if now_fretboard is not None:
                                        hands = self.hand_detector.detect(frame, fretboard=now_fretboard)
                                    else:
                                        hands = self.hand_detector.detect(frame)
                            else:
                                hands = self.hand_detector.detect(frame, prev_hands=prev_hands)
                    
                    # If detection failed, skip this frame but continue processing
                    if hands is None:
                        print(f"Warning: Hand detection failed at frame {i}, skipping...")
                        failed_frames.append(i)
                        # Update UI even for failed frames
                        self.slider.setValue(i)
                        QApplication.processEvents()
                        continue
                    
                    # Update detected_frames (handle both formats)
                    if i not in self.detected_frames:
                        self.detected_frames[i] = (None, hands)
                    else:
                        curr_result = self.detected_frames[i]
                        if isinstance(curr_result, dict):
                            # Update dict format
                            self.detected_frames[i]['hands'] = hands
                        else:
                            # Update tuple format
                            self.detected_frames[i] = (curr_result[0] if len(curr_result) > 0 else None, hands)
                    
                    # Update UI: slider position and colored marks
                    self.slider.setValue(i)
                    self.slider.set_colored_marks(i, QColor("green"))
                    # Process events to update UI
                    QApplication.processEvents()
                except Exception as e:
                    print(f"Error processing frame {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    failed_frames.append(i)
                    # Continue processing next frame
                    continue
            
            # Print summary
            if failed_frames:
                print(f"\nTracking completed with {len(failed_frames)} failed frames: {failed_frames[:10]}{'...' if len(failed_frames) > 10 else ''}")
            else:
                print(f"\nTracking completed successfully for frames {begin_frame} to {end_frame-1}")
        except Exception as e:
            print(f"Fatal error in track_hand_: {e}")
            import traceback
            traceback.print_exc()

    def track_hand(self):
        if self.current_frame is None:
            error_msg = "Please load a video first."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: No video loaded")
            return
        
        # 如果没有设置final_box，启用绘制模式让用户先画框
        if self.final_box is None:
            self.drawing_enabled = True
            self.drawing_mode = 'bb'
            self.bounding_box = None
            # 确保当前帧已显示，以便用户可以画框
            current_frame = self.slider.value()
            self.display_frame(current_frame)
            info_msg = "Please draw a bounding box for hand region on the video, then press Enter to confirm, or click 'Track hand' again to track in full frame."
            print(info_msg)
            self.status.showMessage("Draw bounding box for hand region on the video, then press Enter")
            return
        
        # 如果已经设置了final_box，直接开始跟踪
        self.track_hand_()
    
    def refine_inliers(self):
        begin_frame = min(list(self.detected_frames.keys())) + 1
        try:
            for i in tqdm(range(begin_frame, self.total_frames)):
                if i in self.outlier_frames or i-1 in self.outlier_frames:
                    continue
                if i-1 not in self.detected_frames or i not in self.detected_frames:
                    continue
                frame = self.read_frame(i)

                fretboard = self.detected_frames[i][0].copy()
                fretboard.oriented_bb = self.detected_frames[i-1][0].oriented_bb
                track_flag, fretboard = self.backup_tracker.track(frame, fretboard, is_track_strings=False, is_visualize=False)
                if not track_flag:
                    continue
                self.detected_frames[i] = (fretboard, self.detected_frames[i][1])
        except Exception as e:
            print(e)

    def batch_inspect_track(self):
        # Check if video is loaded
        if self.total_frames is None or self.video_fps is None:
            error_msg = "Please load a video first before batch inspection."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: Video not loaded")
            return
        
        # Check if current frame has detection result
        begin_frame = self.slider.value()
        if begin_frame not in self.detected_frames:
            error_msg = f"Please detect fretboard at frame {begin_frame} first."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: No detection result at current frame")
            return
        
        try:
            frame = self.read_frame(begin_frame)
            
            # Handle both tuple format (old) and dict format (new)
            detection_result = self.detected_frames[begin_frame]
            if isinstance(detection_result, dict):
                detection_result = (detection_result.get('fretboard'), detection_result.get('hands'))
            elif not isinstance(detection_result, tuple):
                detection_result = (detection_result, None)
            
            self.tracker.create_template(frame, detection_result)

            text, okPressed = QInputDialog.getText(self, "Get Text", "Enter end frame:")
            if okPressed and text.strip():
                try:
                    end_frame = int(text.strip())
                except ValueError:
                    print(f"Invalid frame number: '{text}', using default: {self.total_frames}")
                    end_frame = self.total_frames
            else:
                end_frame = self.total_frames
            begin_frame = self.slider.value()+1
            for i in tqdm(range(begin_frame, end_frame)):
                begin_frame = i
                frame = self.read_frame(begin_frame)
                if begin_frame-1 not in self.detected_frames:
                    return
                fretboard = self.detected_frames[begin_frame][0].copy()
                fretboard.oriented_bb = self.detected_frames[begin_frame-1][0].oriented_bb
                fretboard.frets = self.detected_frames[begin_frame-1][0].frets
                track_flag, fretboard = self.backup_tracker.track(frame, fretboard, is_track_strings=False, is_visualize=True)

                if track_flag:
                    # hand_oriented_bb = (fretboard.oriented_bb[0], 
                    #                     (fretboard.oriented_bb[1][0]+200, fretboard.oriented_bb[1][1]),
                    #                     fretboard.oriented_bb[2])
                    # cropped_frame, crop_transform = crop_from_oriented_bb(frame, hand_oriented_bb)
                    
                    # prev_hands = self.detected_frames[begin_frame-1][1]
                    # hands = self.hand_detector.detect(cropped_frame, fretboard=fretboard, crop_transform=crop_transform, prev_hands=prev_hands)
                    hands = None
                    if hands is not None:
                        result = (fretboard, hands)
                    else:
                        result = (fretboard, None)
                    self.detected_frames[begin_frame] = result
                    self.display_frame(begin_frame)
        except Exception as e:
            print(e)

    def inspect_track(self):
        try:
            begin_frame = min(list(self.detected_frames.keys()))
            frame = self.read_frame(begin_frame)
            self.tracker.create_template(frame, self.detected_frames[begin_frame])
            begin_frame = self.slider.value()
            frame = self.read_frame(begin_frame)
            if begin_frame-1 not in self.detected_frames:
                return
            fretboard = self.detected_frames[begin_frame][0].copy()
            fretboard.oriented_bb = self.detected_frames[begin_frame-1][0].oriented_bb
            fretboard.frets = self.detected_frames[begin_frame-1][0].frets
            track_flag, fretboard = self.backup_tracker.track(frame, fretboard, is_track_strings=False, is_visualize=True)

            if track_flag:
                # hand_oriented_bb = (fretboard.oriented_bb[0], 
                #                     (fretboard.oriented_bb[1][0]+200, fretboard.oriented_bb[1][1]),
                #                     fretboard.oriented_bb[2])
                # cropped_frame, crop_transform = crop_from_oriented_bb(frame, hand_oriented_bb)
                
                # prev_hands = self.detected_frames[begin_frame-1][1]
                # hands = self.hand_detector.detect(cropped_frame, fretboard=fretboard, crop_transform=crop_transform, prev_hands=prev_hands)
                if begin_frame in self.detected_frames:
                    hands = self.detected_frames[begin_frame][1]
                else:
                    hands = None
                result = (fretboard, hands)
                self.detected_frames[begin_frame] = result
                self.display_frame(begin_frame)
        except Exception as e:
            print(e)

    def check_outlier(self, key):
        if key-1 not in self.detected_frames:
            return False
        fretboard_prev = self.detected_frames[key-1][0]
        fretboard_now = self.detected_frames[key][0]
        angle_diff = utils.angle_diff_np(fretboard_now.frets[:, 1], fretboard_prev.frets[:, 1])*180/np.pi
        now_pnt1 = utils.line_line_intersection(fretboard_now.frets[0], fretboard_now.strings[0])
        now_pnt2 = utils.line_line_intersection(fretboard_now.frets[-1], fretboard_now.strings[0])
        # now_scale = np.linalg.norm(now_pnt1-now_pnt2)
        prev_pnt1 = utils.line_line_intersection(fretboard_prev.frets[0], fretboard_prev.strings[0])
        prev_pnt2 = utils.line_line_intersection(fretboard_prev.frets[-1], fretboard_prev.strings[0])
        # prev_scale = np.linalg.norm(prev_pnt1-prev_pnt2)
        # scale_diff = np.abs(now_scale - prev_scale) / prev_scale
        pos_diff = np.max((np.linalg.norm(now_pnt1-prev_pnt1), np.linalg.norm(now_pnt2-prev_pnt2)))
        if np.max(angle_diff) > 7 or pos_diff > 15:
            return True
        else:
            return False

    def detect_outliers(self):
        self.outlier_frames = []
        self.slider.colored_marks = {k: QColor("green") for k in self.detected_frames}

        keys = list(self.detected_frames.keys())
        for key in keys[1:]:
            is_outlier = self.check_outlier(key)
            if is_outlier:
                self.outlier_frames.append(key)
                self.slider.set_colored_marks(key, QColor('Red'))
        print(f'a total of {len(self.outlier_frames)} outliers')
    
    def retrack_outliers(self):
        while len(self.outlier_frames) > 0:
            key = self.outlier_frames.pop(0)
            self.slider.setValue(key)

            begin_frame = self.slider.value()
            frame = self.read_frame(begin_frame)
            if begin_frame-1 not in self.detected_frames:
                continue
            fretboard = self.detected_frames[begin_frame-1][0].copy()
            fretboard.strings = self.detected_frames[begin_frame][0].strings
            track_flag, fretboard = self.backup_tracker.track(frame, fretboard, is_track_strings=False, is_visualize=False)
            if not track_flag:
                continue
            # track_flag, fretboard = self.backup_tracker.track(frame, self.detected_frames[begin_frame-1][0], is_visualize=True)
            self.detected_frames[begin_frame][0].frets = fretboard.frets
            self.detected_frames[begin_frame][0].oriented_bb = fretboard.oriented_bb
            # if self.check_outlier(begin_frame+1):
            #     self.outlier_frames.insert(0, begin_frame+1)
        self.detect_outliers()
    
    def batch_delete(self):
        text, okPressed = QInputDialog.getText(self, "Get Text", "Enter range:")
        if okPressed and text.strip():
            try:
                twonumbers = text.split('-')
                if len(twonumbers) < 2:
                    print("Invalid range format. Expected format: 'start-end'")
                    return
                
                if twonumbers[0].strip() == '':
                    start = 0
                else:
                    start = int(twonumbers[0].strip())
                
                if twonumbers[1].strip() == '':
                    end = self.total_frames
                else:
                    end = int(twonumbers[1].strip())
                
                for i in range(start, end):
                    self.detected_frames.pop(i, None)
                print(f"Deleted frames {start} to {end-1}")
            except ValueError as e:
                print(f"Invalid range format: '{text}'. Error: {e}")
        else:
            print("Batch delete cancelled or empty input")
    
    def export_annotated_video(self):
        """Export video with annotations (fretboard and hands) drawn on frames"""
        if self.dir is None or self.total_frames is None:
            error_msg = "Please load a video first."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: No video loaded")
            return
        
        if len(self.detected_frames) == 0:
            error_msg = "No detection data to export. Please perform detection or tracking first."
            print(error_msg)
            self.video_label.setText(error_msg)
            self.status.showMessage("Error: No detection data")
            return
        
        # Ask user for output file path
        output_file, _ = QFileDialog.getSaveFileName(
            self,
            "Save Annotated Video",
            str(self.dir / "annotated_video.mp4"),
            "Video Files (*.mp4 *.avi);;All Files (*)"
        )
        
        if not output_file:
            print("Export cancelled by user")
            return
        
        try:
            # Determine video codec (use mp4v for .mp4, XVID for .avi)
            fourcc_str = 'mp4v' if output_file.lower().endswith('.mp4') else 'XVID'
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            
            # Create video writer
            out = cv2.VideoWriter(
                output_file,
                fourcc,
                self.video_fps,
                (self.frame_width, self.frame_height)
            )
            
            if not out.isOpened():
                error_msg = f"Failed to create video writer. Check if codec '{fourcc_str}' is available."
                print(error_msg)
                self.status.showMessage("Error: Failed to create video writer")
                return
            
            print(f"Exporting annotated video to: {output_file}")
            print(f"Video properties: {self.frame_width}x{self.frame_height}, {self.video_fps} fps, {self.total_frames} frames")
            
            # Process all frames
            frames_with_annotations = 0
            for i in tqdm(range(self.total_frames)):
                # Read frame
                frame = self.read_frame(i)
                if frame is None:
                    print(f"Warning: Failed to read frame {i}, skipping...")
                    continue
                
                # Create a copy for annotation
                annotated_frame = frame.copy()
                
                # Check if this frame has detection data
                if i in self.detected_frames:
                    result = self.detected_frames[i]
                    
                    # Handle both tuple format (old) and dict format (new)
                    if isinstance(result, dict):
                        fretboard = result.get('fretboard')
                        hands = result.get('hands')
                    else:
                        fretboard = result[0] if len(result) > 0 else None
                        hands = result[1] if len(result) > 1 else None
                    
                    # Draw fretboard if available
                    if fretboard is not None:
                        visualize.draw_fretboard(annotated_frame, fretboard)
                        frames_with_annotations += 1
                    
                    # Draw hands if available
                    if hands is not None:
                        visualize.draw_hands(annotated_frame, hands)
                
                # Write frame to video
                out.write(annotated_frame)
                
                # Update UI periodically
                if i % 10 == 0:
                    self.slider.setValue(i)
                    QApplication.processEvents()
            
            # Release video writer
            out.release()
            
            success_msg = f"Annotated video exported successfully!\n\nFile: {output_file}\nFrames with annotations: {frames_with_annotations}/{self.total_frames}"
            print(success_msg)
            self.status.showMessage(f"Video exported: {frames_with_annotations} frames annotated")
            self.video_label.setText(success_msg)
            
        except Exception as e:
            error_msg = f"Error exporting video: {e}"
            print(error_msg)
            self.status.showMessage("Error: Failed to export video")
            import traceback
            traceback.print_exc()
            if 'out' in locals():
                out.release()


if __name__ == "__main__":
    # Dealing with Python relative import issues
    import sys
    import os
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(os.path.dirname(SCRIPT_DIR))
    
    app = QApplication(sys.argv)
    player = VideoPlayer(detector=Detector(), tracker=TrackerLightGlue(), 
                         backup_tracker=Tracker(), hand_detector=HandDetector())

    player.show()
    sys.exit(app.exec())