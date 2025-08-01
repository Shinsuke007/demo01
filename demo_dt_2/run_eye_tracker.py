#!/usr/bin/env python3
"""
高精度アイトラッキングアプリケーション
MediaPipeを使用した人物検出、顔検出、視線追跡システム
"""

import sys
import os

# 必要なライブラリのインポート確認
try:
    import cv2
    import mediapipe as mp
    import numpy as np
    import tkinter as tk
    from sklearn.linear_model import LinearRegression
    print("✓ すべての必要なライブラリがインストールされています")
except ImportError as e:
    print(f"✗ 必要なライブラリがありません: {e}")
    print("pip install -r requirements.txt を実行してください")
    sys.exit(1)

# カメラアクセス確認
def check_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ カメラにアクセスできません")
        return False
    else:
        print("✓ カメラアクセス可能")
        cap.release()
        return True

if __name__ == "__main__":
    print("=== Eye Tracker アプリケーション ===")
    print("システムチェック中...")
    
    # カメラチェック
    if not check_camera():
        sys.exit(1)
    
    # アプリケーション起動
    from eye_tracker import EyeTracker
    
    print("\n起動中...")
    print("使用方法:")
    print("1. '視線追跡開始' をクリックして視線追跡を開始")
    print("2. カメラ画面で 'q' キーを押すと終了")
    print("3. 緑の枠: 人物検出、青い線: 目の輪郭、黄色い点: 瞳孔")
    print("4. GUIの青い点が推定視線位置を表示")
    
    tracker = EyeTracker()
    tracker.run()