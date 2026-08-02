#!/usr/bin/env python3
import cv2
import numpy as np
import serial
import struct
import threading
import time
import rospy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from flask import Flask, Response, request, jsonify

# ==========================
# ROS相机话题
# ==========================
IMAGE_TOPIC = "/usb_cam/image_raw"

# ==========================
# A板USB串口参数
# ==========================
A_BOARD_PORT = "/dev/ttyUSB0"
A_BOARD_BAUD = 115200

# ==========================
# 视觉相机参数
# ==========================
FX = 333.38
FY = 332.08
CX = 310.45
CY = 250.34
DISTORTION_COEFFICIENTS = np.array([-0.0065, -0.0211, 0.000057, 0.000214, 0.0], dtype=np.float64)
CAMERA_MATRIX = np.array([
    [FX, 0.0, CX],
    [0.0, FY, CY],
    [0.0, 0.0, 1.0]
], dtype=np.float64)
BEST_GRAB_DISTANCE_MM = 120
X_MIN = 0
X_MAX = 350
Y_MIN = -200 
Y_MAX = 200 
AIM_TOLERANCE = 45

# 颜色阈值配置（仅保留红蓝）
COLOR_RANGES = {
    "red1":  (np.array([0, 95, 35]),  np.array([10, 255, 255])),
    "red2":  (np.array([170, 95, 35]), np.array([180, 255, 255])),
    "blue":  (np.array([95, 95, 35]),  np.array([130, 255, 255])),
}

# 椭圆扁平度阈值（minor/major），用于筛选不同扁平程度的椭圆目标
ELLIPSE_FLATNESS_MIN = 0.30
ELLIPSE_FLATNESS_MAX = 0.95

# 椭圆面积范围（像素面积），用于进一步筛选目标（min..max）
ELLIPSE_AREA_MIN = 89
ELLIPSE_AREA_MAX = 2472

# 最小轮廓面积，用于去噪（保守值，仍然用于初步筛选）
TARGET_MIN_AREA = 89

# ==========================
# 线程锁与全局共享变量
# ==========================
data_lock = threading.Lock()
frame_lock = threading.Lock()

# A板数据
chassis_to_seat_dist = 300
grab_extend_dist = 0
claw_to_ground_height = 0
last_distance_mm = 300

# 状态变量
# 当前网页选择的颜色 (None, 'red', 'blue')，由前端按钮控制
selected_color = None
color_lock = threading.Lock()

# FPS统计
fps = 0
frame_count = 0
fps_start_time = time.time()

# 网页推流全局画面缓存
output_frame = None

bridge = CvBridge()

# ==========================
# Flask 网页服务器初始化
# ==========================
app = Flask(__name__)

# ==========================
# 打开串口
# ==========================
try:
    a_board = serial.Serial(
        A_BOARD_PORT,
        A_BOARD_BAUD,
        timeout=0.01,
        write_timeout=0.1
    )
    a_board.reset_input_buffer()
    a_board.reset_output_buffer()
    print("✅ A板USB串口打开成功:", A_BOARD_PORT)
except Exception as e:
    a_board = None
    print("❌ A板USB串口打开失败")
    print(e)

# ==========================
# 工具函数与算法逻辑（保持原样）
# ==========================
def limit(value, min_value, max_value):
    return max(min_value, min(max_value, value))

def read_a_board():
    global chassis_to_seat_dist, grab_extend_dist, claw_to_ground_height, last_distance_mm
    if a_board is None or not a_board.is_open:
        return
    try:
        if a_board.in_waiting < 9:
            return
        head = a_board.read(1)
        if head != b'\xAA':
            a_board.reset_input_buffer()
            return
        data = a_board.read(6)
        tail = a_board.read(2)
        if tail != b'\x0D\x0A':
            a_board.reset_input_buffer()
            return
        dist, extend, height = struct.unpack(">HHH", data)
        with data_lock:
            if 0 <= dist <= 5000:
                chassis_to_seat_dist = dist
                last_distance_mm = dist
            if 0 <= extend <= 5000:
                grab_extend_dist = extend
            if 0 <= height <= 5000:
                claw_to_ground_height = height
    except Exception as e:
        a_board.reset_input_buffer()

def a_board_loop():
    rate = rospy.Rate(50)
    while not rospy.is_shutdown():
        read_a_board()
        rate.sleep()

def find_color_contours(frame, lower_color, upper_color, min_area=TARGET_MIN_AREA):
    """返回指定颜色阈值下的轮廓列表（已做开闭/腐蚀膨胀去噪）。
    不再在此函数内选择“面积最大”的目标，调用方自行决定如何处理每个轮廓。
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_color, upper_color)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        filtered.append(c)
    return filtered


def find_elliptical_targets(frame, lower_color, upper_color, min_area=TARGET_MIN_AREA, flat_min=ELLIPSE_FLATNESS_MIN, flat_max=ELLIPSE_FLATNESS_MAX):
    """在指定颜色阈值下找到近似椭圆的轮廓，返回每个合法椭圆的参数列表。
    返回列表项为 (center, axes, angle, bounding_rect)
    - center: (cx, cy)
    - axes: (major, minor)  (major >= minor)
    - angle: ellipse rotation angle
    - bounding_rect: (x,y,w,h)
    只保留扁平度（minor/major）在 [flat_min, flat_max] 范围内的椭圆。
    """
    contours = find_color_contours(frame, lower_color, upper_color, min_area=min_area)
    results = []
    for c in contours:
        if len(c) < 5:
            continue
        try:
            ellipse = cv2.fitEllipse(c)
        except Exception:
            continue
        (cx, cy), (MA, ma), angle = ellipse
        # MA, ma are axes lengths;确保 MA 为长轴
        major = max(MA, ma)
        minor = min(MA, ma)
        if minor <= 0 or major <= 0:
            continue
        flatness = minor / major
        if flatness < flat_min or flatness > flat_max:
            continue
        # 计算椭圆像素面积：pi * (major/2) * (minor/2) = pi * major * minor / 4
        ellipse_area = (np.pi * major * minor) / 4.0
        if ellipse_area < ELLIPSE_AREA_MIN or ellipse_area > ELLIPSE_AREA_MAX:
            continue
        x, y, w, h = cv2.boundingRect(c)
        results.append(((int(cx), int(cy)), (int(major), int(minor)), angle, (x, y, w, h)))
    return results




def calculate_gantry(cx, distance_mm):
    pixel_offset = cx - CX
    y_mm = pixel_offset / FX * distance_mm
    y_mm = limit(y_mm, Y_MIN, Y_MAX)
    return int(y_mm)

def draw_crosshair(frame, center_x, center_y, color):
    gap, length, thickness = 10, 28, 2
    cv2.line(frame, (center_x, center_y - gap), (center_x, center_y - gap - length), color, thickness)
    cv2.line(frame, (center_x, center_y + gap), (center_x, center_y + gap + length), color, thickness)
    cv2.line(frame, (center_x - gap, center_y), (center_x - gap - length, center_y), color, thickness)
    cv2.line(frame, (center_x + gap, center_y), (center_x + gap + length, center_y), color, thickness)
    cv2.circle(frame, (center_x, center_y), 3, color, -1)


# ==========================
# 图像核心处理逻辑
# ==========================
def process_frame(frame):
    """简化后的处理流程：
    - 仅识别前端按钮选定的颜色（'red' 或 'blue'）；
    - 未选择任何颜色时不执行任何颜色识别（仅显示基本信息和十字准心）
    - 不使用任何平滑/状态机/合并逻辑；只识别近似椭圆轮廓并根据扁平度筛选
    - 对每个识别到的椭圆绘制黄色矩形并画对角线
    """
    global fps, frame_count, fps_start_time

    # 对输入图像进行相机畸变校正，使用预设的内参和畸变系数
    frame = cv2.undistort(frame, CAMERA_MATRIX, DISTORTION_COEFFICIENTS, None, CAMERA_MATRIX)
    height, width = frame.shape[:2]
    center_x, center_y = int(CX), int(CY)

    with data_lock:
        distance_mm = last_distance_mm
        seat_dist = chassis_to_seat_dist
        grab_ext = grab_extend_dist
        claw_h = claw_to_ground_height

    with color_lock:
        sel_color = selected_color

    message = "NO SELECTION"
    crosshair_color = (0, 0, 255)
    y_out = 0

    if sel_color == 'blue':
        message = "BLUE"
        crosshair_color = (0, 255, 255)
        lower_blue, upper_blue = COLOR_RANGES['blue']
        ellipses = find_elliptical_targets(frame, lower_blue, upper_blue)
        # 对每个椭圆目标绘制黄色矩形和对角线
        for idx, (center, axes, angle, (x, y, w, h)) in enumerate(ellipses):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x + w, y), (x, y + h), (0, 255, 255), 2)
            cv2.circle(frame, center, 4, (0, 255, 255), -1)
            # 对第一个检测到的目标计算物理坐标输出
            if idx == 0:
                cx, cy = center
                y_out = calculate_gantry(cx, distance_mm)

    elif sel_color == 'red':
        message = "RED"
        crosshair_color = (0, 255, 255)
        lower_red1, upper_red1 = COLOR_RANGES['red1']
        lower_red2, upper_red2 = COLOR_RANGES['red2']
        ellipses1 = find_elliptical_targets(frame, lower_red1, upper_red1)
        ellipses2 = find_elliptical_targets(frame, lower_red2, upper_red2)
        ellipses = ellipses1 + ellipses2
        for idx, (center, axes, angle, (x, y, w, h)) in enumerate(ellipses):
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x + w, y), (x, y + h), (0, 255, 255), 2)
            cv2.circle(frame, center, 4, (0, 255, 255), -1)
            if idx == 0:
                cx, cy = center
                y_out = calculate_gantry(cx, distance_mm)

    else:
        # 未选择颜色时，不执行任何颜色识别
        message = "NO SELECTION"

    # 基础叠加信息
    draw_crosshair(frame, center_x, center_y, crosshair_color)
    cv2.putText(frame, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, crosshair_color, 2)
    cv2.putText(frame, f"Y: {y_out} mm", (480, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
    cv2.putText(frame, f"SeatDist: {seat_dist}mm", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv2.putText(frame, f"GrabExt: {grab_ext}mm", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv2.putText(frame, f"ClawHeight: {claw_h}mm", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    frame_count += 1
    if time.time() - fps_start_time >= 1.0:
        fps = frame_count / (time.time() - fps_start_time)
        frame_count = 0
        fps_start_time = time.time()
    cv2.putText(frame, f"FPS: {fps:.1f}", (480, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    return frame

# ==========================
# ROS图像回调
# ==========================
def image_callback(msg):
    global output_frame
    try:
        frame = bridge.imgmsg_to_cv2(msg, "bgr8")
    except CvBridgeError as e:
        rospy.logerr(f"图像转换失败: {e}")
        return

    processed = process_frame(frame)
    
    # 将处理后的画面存入全局变量，供Flask推流线程读取
    with frame_lock:
        output_frame = processed.copy()

# ==========================
# Flask 路由与流生成器
# ==========================
def generate_frames():
    global output_frame
    while not rospy.is_shutdown():
        with frame_lock:
            if output_frame is None:
                time.sleep(0.03) # 没帧时稍微等待，降低CPU占用
                continue
            # 将 OpenCV 的 BGR 图像编码为 JPEG 格式
            ret, buffer = cv2.imencode('.jpg', output_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ret:
                continue
            frame_bytes = buffer.tobytes()
        
        # 使用 multipart/x-mixed-replace 格式连续输出图片帧
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03) # 限制推流发送速率，约 30 FPS，防止挤爆带宽

@app.route('/video_feed')
def video_feed():
    # 返回流媒体响应
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    # 带有红/蓝按钮的简易网页，按钮点击会切换服务器识别目标颜色
    return """
    <html>
      <head>
        <title>OrangePi Vision Stream</title>
        <meta charset="utf-8" />
        <style>
          body { margin: 0; background-color: #333; display: flex; justify-content: center; align-items: center; height: 100vh; }
          #container { display:flex;flex-direction:column;align-items:center; }
          img { max-width: 90vw; max-height: 75vh; box-shadow: 0 0 20px rgba(0,0,0,0.5); }
          .btn { border:none;padding:10px 18px;margin:5px;border-radius:6px;color:#fff;font-weight:bold;cursor:pointer }
          #btn_red { background:#ff6666 }
          #btn_blue { background:#6699ff }
        </style>
      </head>
      <body>
        <div id="container">
          <img id="video" src="/video_feed">
          <div style="margin-top:8px;">
            <button id="btn_red" class="btn" onclick="toggle('red')">红色</button>
            <button id="btn_blue" class="btn" onclick="toggle('blue')">蓝色</button>
          </div>
        </div>

        <script>
          async function setColor(c){
            const res = await fetch('/set_color?color=' + encodeURIComponent(c));
            return res.json();
          }
          function updateButtons(sel){
            const red = document.getElementById('btn_red');
            const blue = document.getElementById('btn_blue');
            // 恢复默认亮度
            red.style.filter = 'brightness(100%)';
            blue.style.filter = 'brightness(100%)';
            if(sel === 'red'){
              red.style.filter = 'brightness(60%)';
            } else if(sel === 'blue'){
              blue.style.filter = 'brightness(60%)';
            }
          }
          async function toggle(c){
            try{
              const data = await setColor(c);
              updateButtons(data.selected || null);
            }catch(e){ console.error(e) }
          }
          // 页面加载时查询当前选择
          (async function(){
            try{
              const r = await fetch('/get_color');
              const j = await r.json();
              updateButtons(j.selected || null);
            }catch(e){ }
          })();
        </script>
      </body>
    </html>
    """


@app.route('/set_color')
def set_color_route():
    global selected_color
    color = request.args.get('color', '').lower()
    with color_lock:
        if color in ('red', 'blue'):
            # 再次按下同色则取消选择
            if selected_color == color:
                selected_color = None
            else:
                selected_color = color
        else:
            selected_color = None
        return jsonify({'selected': selected_color})


@app.route('/get_color')
def get_color_route():
    with color_lock:
        return jsonify({'selected': selected_color})

# ==========================
# 主程序
# ==========================
if __name__ == "__main__":
    rospy.init_node("orange_vision_web_node", anonymous=True)
    
    # 订阅图像
    rospy.Subscriber(IMAGE_TOPIC, Image, image_callback, queue_size=1, buff_size=2**20)

    # 启动串口读取线程
    uart_thread = threading.Thread(target=a_board_loop, daemon=True)
    uart_thread.start()

    print("="*50)
    print("📷 订阅图像话题:", IMAGE_TOPIC)
    print("🔌 A板串口状态:", A_BOARD_PORT if a_board else "未连接")
    print("🌐 网页推流服务器即将启动...")
    print("="*50)

    # ⚠️ 在子线程中启动 Flask 服务，防止阻塞 ROS 的主线程 spin
    # host='0.0.0.0' 代表允许局域网内任意 IP 访问，端口设为 5000
    flask_thread = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, threaded=True), daemon=True)
    flask_thread.start()

    try:
        rospy.spin()
    except KeyboardInterrupt:
        print("\n🛑 程序手动退出")
    finally:
        if a_board and a_board.is_open:
            a_board.close()
            print("✅ 串口已安全关闭")
