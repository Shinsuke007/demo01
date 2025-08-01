import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import ttk
import threading
import time
from sklearn.linear_model import LinearRegression
import math


class EyeTracker:
    def __init__(self):
        # MediaPipe設定
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # 人体検出用のFace Detection
        self.mp_face_detection = mp.solutions.face_detection
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.7
        )
        
        # カメラ設定
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # 視線追跡設定
        self.calibration_points = []
        self.calibration_gaze_points = []
        self.is_calibrating = False
        self.calibration_model = None
        self.current_gaze_point = (0, 0)
        self.person_detected = False
        
        # ゲーム機能設定
        self.game_mode = False
        self.targets = []
        self.target_states = {}
        self.gaze_timer = {}
        self.gaze_threshold = 50  # 視線がターゲットに近いと判定する距離
        self.gaze_duration = 1.0  # 色変更に必要な視線停留時間（秒）
        self.next_target_number = 1  # 次にクリックすべき数字
        
        # 目の重要な特徴点インデックス
        self.LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        # 虹彩の特徴点インデックス
        self.LEFT_IRIS_INDICES = [474, 475, 476, 477]
        self.RIGHT_IRIS_INDICES = [469, 470, 471, 472]
        
        # 目の輪郭を描画するためのインデックス
        self.LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
        self.RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
        
        self.setup_gui()
        
    def setup_gui(self):
        self.root = tk.Tk()
        self.root.title("Eye Tracker")
        self.root.geometry("800x600")
        
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        self.control_frame = ttk.Frame(self.main_frame)
        self.control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        
        
        self.track_btn = ttk.Button(
            self.control_frame, 
            text="視線追跡開始", 
            command=self.start_tracking
        )
        self.track_btn.pack(side=tk.LEFT, padx=5)
        
        self.game_btn = ttk.Button(
            self.control_frame, 
            text="ゲームモード", 
            command=self.toggle_game_mode
        )
        self.game_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = ttk.Button(
            self.control_frame, 
            text="停止", 
            command=self.stop_tracking
        )
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        self.canvas = tk.Canvas(self.main_frame, bg='white', width=600, height=400)
        self.canvas.pack(side=tk.TOP, padx=10, pady=10)
        
        # 右下に小窓フレームを作成
        self.minimap_frame = tk.Frame(self.canvas, bg='darkgray', relief='solid', bd=3)
        self.minimap_canvas = tk.Canvas(self.minimap_frame, bg='white', width=150, height=100, highlightthickness=1, highlightbackground='black')
        self.minimap_canvas.pack(padx=2, pady=2)
        self.minimap_label = tk.Label(self.minimap_frame, text="📍 視線追跡", bg='darkgray', fg='white', font=('Arial', 9, 'bold'))
        self.minimap_label.pack(pady=(0, 2))
        
        # 小窓を右下に配置（位置を微調整）
        self.canvas.create_window(430, 290, window=self.minimap_frame, anchor=tk.NW)
        
        self.info_label = ttk.Label(self.main_frame, text="準備完了 - 視線追跡開始ボタンをクリック")
        self.info_label.pack(side=tk.TOP, pady=5)
        
        self.tracking_active = False
        self.setup_game_targets()
        
    def get_eye_center(self, landmarks, eye_indices):
        eye_points = []
        for idx in eye_indices:
            if idx < len(landmarks):
                eye_points.append([landmarks[idx].x, landmarks[idx].y])
        
        if eye_points:
            eye_center = np.mean(eye_points, axis=0)
            return eye_center
        return None
    
    def get_iris_center(self, landmarks, iris_indices):
        iris_points = []
        for idx in iris_indices:
            if idx < len(landmarks):
                iris_points.append([landmarks[idx].x, landmarks[idx].y])
        
        if iris_points:
            iris_center = np.mean(iris_points, axis=0)
            return iris_center
        return None
    
    def calculate_gaze_direction(self, left_eye_center, right_eye_center, left_iris_center, right_iris_center):
        if (left_eye_center is None or right_eye_center is None or 
            left_iris_center is None or right_iris_center is None):
            return None
            
        left_gaze_vector = left_iris_center - left_eye_center
        right_gaze_vector = right_iris_center - right_eye_center
        
        avg_gaze_vector = (left_gaze_vector + right_gaze_vector) / 2
        
        # 下向き視線の精度向上のための改善
        # X軸（水平）の感度を調整
        gaze_x = avg_gaze_vector[0] * 1200
        
        # Y軸（垂直）の感度を強化し、下向き視線を改善
        # 下向きの場合（正の値）により大きな係数を適用
        if avg_gaze_vector[1] > 0:  # 下向き
            gaze_y = avg_gaze_vector[1] * 1500  # 下向きの感度を50%向上
        else:  # 上向き
            gaze_y = avg_gaze_vector[1] * 1200
        
        # 非線形補正を適用して小さな動きを強調
        gaze_x_sign = 1 if gaze_x >= 0 else -1
        gaze_y_sign = 1 if gaze_y >= 0 else -1
        
        gaze_x = gaze_x_sign * math.pow(abs(gaze_x), 1.1)
        gaze_y = gaze_y_sign * math.pow(abs(gaze_y), 1.1)
        
        return (gaze_x, gaze_y)
    
    def start_calibration(self):
        self.is_calibrating = True
        self.calibration_points = []
        self.calibration_gaze_points = []
        
        calibration_positions = [
            (100, 100), (300, 100), (500, 100),
            (100, 200), (300, 200), (500, 200),
            (100, 300), (300, 300), (500, 300)
        ]
        
        def calibration_process():
            for i, (x, y) in enumerate(calibration_positions):
                self.canvas.delete("all")
                self.canvas.create_oval(x-10, y-10, x+10, y+10, fill="red", outline="red")
                self.info_label.config(text=f"赤い点を見つめてください ({i+1}/9)")
                
                time.sleep(3)
                
                gaze_data = self.capture_gaze_data()
                if gaze_data:
                    self.calibration_points.append([x, y])
                    self.calibration_gaze_points.append(gaze_data)
            
            self.train_calibration_model()
            self.is_calibrating = False
            self.canvas.delete("all")
            self.info_label.config(text="キャリブレーション完了")
        
        threading.Thread(target=calibration_process, daemon=True).start()
    
    def capture_gaze_data(self):
        samples = []
        for _ in range(30):
            ret, frame = self.cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(frame_rgb)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    
                    left_eye_center = self.get_eye_center(landmarks, self.LEFT_EYE_INDICES)
                    right_eye_center = self.get_eye_center(landmarks, self.RIGHT_EYE_INDICES)
                    left_iris_center = self.get_iris_center(landmarks, self.LEFT_IRIS_INDICES)
                    right_iris_center = self.get_iris_center(landmarks, self.RIGHT_IRIS_INDICES)
                    
                    gaze_direction = self.calculate_gaze_direction(
                        left_eye_center, right_eye_center, 
                        left_iris_center, right_iris_center
                    )
                    
                    if gaze_direction:
                        samples.append(gaze_direction)
            
            time.sleep(0.033)
        
        if samples:
            return np.mean(samples, axis=0)
        return None
    
    def train_calibration_model(self):
        if len(self.calibration_points) >= 5:
            X = np.array(self.calibration_gaze_points)
            y = np.array(self.calibration_points)
            
            self.calibration_model = LinearRegression()
            self.calibration_model.fit(X, y)
            
            print("キャリブレーションモデルが作成されました")
    
    def setup_game_targets(self):
        """ゲーム用の数字ターゲットを設定"""
        self.targets = [
            {"number": 1, "x": 100, "y": 100, "color": "red", "original_color": "red"},
            {"number": 2, "x": 500, "y": 100, "color": "red", "original_color": "red"},
            {"number": 3, "x": 300, "y": 200, "color": "red", "original_color": "red"},
            {"number": 4, "x": 150, "y": 300, "color": "red", "original_color": "red"},
            {"number": 5, "x": 450, "y": 300, "color": "red", "original_color": "red"}
        ]
        
        for target in self.targets:
            self.target_states[target["number"]] = "normal"  # normal, gazed
            self.gaze_timer[target["number"]] = 0
    
    def toggle_game_mode(self):
        """ゲームモードの切り替え"""
        self.game_mode = not self.game_mode
        if self.game_mode:
            self.game_btn.config(text="通常モード")
            self.info_label.config(text="ゲームモード - 数字1から順番に見つめてください")
            self.next_target_number = 1  # ゲーム開始時に1から始める
            # 全ターゲットの色をリセット
            for target in self.targets:
                target["color"] = target["original_color"]
                self.target_states[target["number"]] = "normal"
            self.draw_game_targets()
        else:
            self.game_btn.config(text="ゲームモード")
            self.info_label.config(text="通常モード")
            self.canvas.delete("target")
    
    def draw_game_targets(self):
        """ゲーム用ターゲットを描画"""
        self.canvas.delete("target")
        for target in self.targets:
            # 円を描画
            self.canvas.create_oval(
                target["x"]-25, target["y"]-25, 
                target["x"]+25, target["y"]+25, 
                fill=target["color"], outline="black", width=2,
                tags="target"
            )
            # 数字を描画
            self.canvas.create_text(
                target["x"], target["y"], 
                text=str(target["number"]), 
                font=("Arial", 20, "bold"), 
                fill="white",
                tags="target"
            )
    
    def check_gaze_on_targets(self, gaze_x, gaze_y):
        """視線がターゲットに当たっているかチェック（厳密な順番制約付き）"""
        current_time = time.time()
        
        for target in self.targets:
            distance = math.sqrt((gaze_x - target["x"])**2 + (gaze_y - target["y"])**2)
            
            if distance <= self.gaze_threshold:
                # 厳密な順番制約：次にクリックすべき数字と完全に一致する場合のみ処理
                if target["number"] == self.next_target_number and self.target_states[target["number"]] != "gazed":
                    if self.target_states[target["number"]] == "normal":
                        self.gaze_timer[target["number"]] = current_time
                        self.target_states[target["number"]] = "gazing"
                    elif self.target_states[target["number"]] == "gazing":
                        if current_time - self.gaze_timer[target["number"]] >= self.gaze_duration:
                            # 十分な時間見つめた - 色を変更（順番が正しい場合のみ）
                            target["color"] = "green"
                            self.target_states[target["number"]] = "gazed"
                            print(f"ターゲット {target['number']} がクリアされました！")
                            # 次のターゲット番号を設定
                            self.next_target_number += 1
                            if self.next_target_number > 5:
                                print("全てのターゲットをクリアしました！")
                elif target["number"] != self.next_target_number:
                    # 順番が違う数字を見た場合：何も起こらない
                    #gazing状態をリセットして間違った数字の進行を防ぐ
                    if target["number"] in self.target_states and self.target_states[target["number"]] == "gazing":
                        self.target_states[target["number"]] = "normal"
            else:
                # ターゲットから視線が外れた
                if target["number"] in self.target_states and self.target_states[target["number"]] == "gazing":
                    self.target_states[target["number"]] = "normal"
        
        # ターゲットを再描画
        if self.game_mode:
            self.draw_game_targets()
    
    def start_tracking(self):
        self.tracking_active = True
        self.track_gaze()
    
    def stop_tracking(self):
        self.tracking_active = False
        self.info_label.config(text="追跡を停止しました")
    
    def track_gaze(self):
        def tracking_loop():
            while self.tracking_active:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, _ = frame.shape
                
                # 人物検出
                detection_results = self.face_detection.process(frame_rgb)
                self.person_detected = False
                
                if detection_results.detections:
                    self.person_detected = True
                    
                    # 顔の境界ボックスを描画
                    for detection in detection_results.detections:
                        bbox = detection.location_data.relative_bounding_box
                        x = int(bbox.xmin * w)
                        y = int(bbox.ymin * h)
                        width = int(bbox.width * w)
                        height = int(bbox.height * h)
                        
                        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                        cv2.putText(frame, f'Person: {detection.score[0]:.2f}', 
                                   (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # 顔メッシュ検出
                    mesh_results = self.face_mesh.process(frame_rgb)
                    
                    if mesh_results.multi_face_landmarks:
                        landmarks = mesh_results.multi_face_landmarks[0].landmark
                        
                        # 目の輪郭を描画
                        self.draw_eye_contours(frame, landmarks, w, h)
                        
                        # 虹彩を描画
                        self.draw_iris_points(frame, landmarks, w, h)
                        
                        left_eye_center = self.get_eye_center(landmarks, self.LEFT_EYE_INDICES)
                        right_eye_center = self.get_eye_center(landmarks, self.RIGHT_EYE_INDICES)
                        left_iris_center = self.get_iris_center(landmarks, self.LEFT_IRIS_INDICES)
                        right_iris_center = self.get_iris_center(landmarks, self.RIGHT_IRIS_INDICES)
                        
                        gaze_direction = self.calculate_gaze_direction(
                            left_eye_center, right_eye_center, 
                            left_iris_center, right_iris_center
                        )
                        
                        if gaze_direction:
                            # 視線方向を画面座標にマッピング（簡易版）
                            x = 300 + gaze_direction[0] * 50
                            y = 200 + gaze_direction[1] * 50
                            x = max(0, min(600, x))
                            y = max(0, min(400, y))
                            
                            self.canvas.delete("gaze_point")
                            self.canvas.create_oval(
                                x-5, y-5, x+5, y+5, 
                                fill="blue", outline="blue", 
                                tags="gaze_point"
                            )
                            
                            self.current_gaze_point = (x, y)
                            self.update_minimap(x, y)
                            
                            if self.game_mode:
                                self.check_gaze_on_targets(x, y)
                                completed_targets = sum(1 for target in self.targets if target["color"] == "green")
                                if self.next_target_number <= 5:
                                    self.info_label.config(text=f"次は数字{self.next_target_number}を見つめて！ 進行: {completed_targets}/5 - 視線位置: ({int(x)}, {int(y)})")
                                else:
                                    self.info_label.config(text=f"ゲームクリア！ {completed_targets}/5 完了 - 視線位置: ({int(x)}, {int(y)})")
                            else:
                                self.info_label.config(text=f"視線位置: ({int(x)}, {int(y)})")
                        else:
                            if self.game_mode:
                                self.info_label.config(text="ゲームモード - 視線を検出中...")
                            else:
                                self.info_label.config(text="視線を検出中...")
                    else:
                        self.info_label.config(text="顔の詳細を検出中...")
                else:
                    self.info_label.config(text="人物を検出していません")
                    cv2.putText(frame, 'No Person Detected', (50, 50), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                # OpenCVウィンドウの表示（macOS対応）
                try:
                    # macOSでのNSException回避のため表示頻度を調整
                    if hasattr(self, '_frame_counter'):
                        self._frame_counter += 1
                    else:
                        self._frame_counter = 0
                    
                    # 3フレームに1回表示することで安定性を向上
                    if self._frame_counter % 3 == 0:
                        cv2.imshow('Eye Tracker Camera', frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                except Exception as e:
                    print(f"OpenCVウィンドウ表示エラー: {e}")
                    break
                    
                time.sleep(0.033)
        
        threading.Thread(target=tracking_loop, daemon=True).start()
    
    def draw_eye_contours(self, frame, landmarks, w, h):
        # 左目の輪郭を描画
        left_eye_points = []
        for idx in self.LEFT_EYE_CONTOUR:
            if idx < len(landmarks):
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                left_eye_points.append((x, y))
        
        if left_eye_points:
            cv2.polylines(frame, [np.array(left_eye_points)], True, (255, 0, 0), 2)
        
        # 右目の輪郭を描画
        right_eye_points = []
        for idx in self.RIGHT_EYE_CONTOUR:
            if idx < len(landmarks):
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                right_eye_points.append((x, y))
        
        if right_eye_points:
            cv2.polylines(frame, [np.array(right_eye_points)], True, (255, 0, 0), 2)
    
    def draw_iris_points(self, frame, landmarks, w, h):
        # 左目の虹彩を描画
        for idx in self.LEFT_IRIS_INDICES:
            if idx < len(landmarks):
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
        
        # 右目の虹彩を描画
        for idx in self.RIGHT_IRIS_INDICES:
            if idx < len(landmarks):
                x = int(landmarks[idx].x * w)
                y = int(landmarks[idx].y * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
    
    def update_minimap(self, gaze_x, gaze_y):
        """小窓に視線位置を表示"""
        # 小窓をクリア
        self.minimap_canvas.delete("all")
        
        # 小窓のサイズ
        minimap_width = 150
        minimap_height = 100
        
        # メイン画面から小窓への座標変換
        minimap_x = (gaze_x / 600) * minimap_width
        minimap_y = (gaze_y / 400) * minimap_height
        
        # 画面全体を表すグリッドを描画（より詳細に）
        for i in range(1, 6):
            x = (i * minimap_width) / 6
            self.minimap_canvas.create_line(x, 0, x, minimap_height, fill="lightgray", width=1)
        for j in range(1, 4):
            y = (j * minimap_height) / 4
            self.minimap_canvas.create_line(0, y, minimap_width, y, fill="lightgray", width=1)
        
        # 外枠を描画
        self.minimap_canvas.create_rectangle(1, 1, minimap_width-1, minimap_height-1, outline="gray", width=2)
        
        # 現在の視線位置を赤い点で表示（より目立つように）
        self.minimap_canvas.create_oval(
            minimap_x-4, minimap_y-4, 
            minimap_x+4, minimap_y+4, 
            fill="red", outline="darkred", width=2
        )
        
        # 視線の軌跡を薄く表示（オプション）
        # ここでは現在位置のみ表示
        
        # 座標テキストを表示（背景付き）
        coord_text = f"({int(gaze_x)}, {int(gaze_y)})"
        # 背景
        text_bg = self.minimap_canvas.create_rectangle(
            10, minimap_height-20, minimap_width-10, minimap_height-5, 
            fill="lightblue", outline="blue", width=1
        )
        # テキスト
        self.minimap_canvas.create_text(
            minimap_width//2, minimap_height-12, 
            text=coord_text, font=('Arial', 8, 'bold'), fill="darkblue"
        )
    
    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()
    
    def on_closing(self):
        self.tracking_active = False
        self.cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()


if __name__ == "__main__":
    tracker = EyeTracker()
    tracker.run()