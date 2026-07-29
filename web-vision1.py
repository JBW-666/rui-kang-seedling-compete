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
IMAGE_TOPIC = "/ascamera_hp60c/rgb0/image"

# ==========================
# A板USB串口参数
# ==========================
A_BOARD_PORT = "/dev/ttyUSB0"
A_BOARD_BAUD = 115200

# ==========================
# 视觉参数
# ==========================
FX = 660 
BEST_GRAB_DISTANCE_MM = 120
X_MIN = 0
X_MAX = 350
Y_MIN = -200 
Y_MAX = 200 
AIM_TOLERANCE = 45 
TARGET_MIN_AREA = 80 

# 颜色阈值配置（仅保留红蓝）
COLOR_RANGES = {
    "red1":  (np.array([0, 100, 80]),  np.array([10, 255, 255])),
    "red2":  (np.array([170, 100, 80]), np.array([180, 255, 255])),
    "blue":  (np.array([95, 100, 80]),  np.array([130, 255, 255])),
}

# 椭圆扁平度阈值（minor/major），用于筛选不同扁平程度的椭圆目标
ELLIPSE_FLATNESS_MIN = 0.25
ELLIPSE_FLATNESS_MAX = 0.95

# 最小轮廓面积，用于去噪
TARGET_MIN_AREA = 80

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
        x, y, w, h = cv2.boundingRect(c)
        results.append(((int(cx), int(cy)), (int(major), int(minor)), angle, (x, y, w, h)))
    return results

def merge_nearby_targets(targets, distance_threshold=50):
    if not targets:
        return []
    merged = []
    used = [False] * len(targets)
    for i in range(len(targets)):
        if used[i]:
            continue
        x1, y1, w1, h1, a1 = targets[i]
        cx1 = x1 + w1//2
        cy1 = y1 + h1//2
        min_x, min_y, max_x, max_y = x1, y1, x1 + w1, y1 + h1
        used[i] = True
        for j in range(len(targets)):
            if i == j or used[j]:
                continue
            x2, y2, w2, h2, a2 = targets[j]
            cx2 = x2 + w2//2
            cy2 = y2 + h2//2
            dist = np.hypot(cx1 - cx2, cy1 - cy2)
            if dist < distance_threshold:
                used[j] = True
                min_x = min(min_x, x2)
                min_y = min(min_y, y2)
                max_x = max(max_x, x2 + w2)
                max_y = max(max_y, y2 + h2)
        merged.append((min_x, min_y, max_x - min_x, max_y - min_y, 0))
    return merged

def find_multi_target(frame, center_x, center_y):
    lower_green, upper_green = COLOR_RANGES["green"]
    lower_red1, upper_red1 = COLOR_RANGES["red1"]
    lower_red2, upper_red2 = COLOR_RANGES["red2"]
    lower_blue, upper_blue = COLOR_RANGES["blue"]
    green_target, green_all = find_color_target(frame, lower_green, upper_green, TARGET_MIN_AREA, prioritize_closest=True, center_x=center_x, center_y=center_y)
    if green_target is not None:
        return green_target, "GREEN", [], []
    _, red_all1 = find_color_target(frame, lower_red1, upper_red1, TARGET_MIN_AREA)
    _, red_all2 = find_color_target(frame, lower_red2, upper_red2, TARGET_MIN_AREA)
    red_all = red_all1 + red_all2
    _, blue_all = find_color_target(frame, lower_blue, upper_blue, TARGET_MIN_AREA)
    return None, "MIX", red_all, blue_all

def smooth_target(target, key='default'):
    """对指定 key 的目标框做指数平滑并在短暂丢失时保持预测值。
    每种颜色使用独立的平滑状态，以免切换颜色时干扰。
    """
    global smooth_states, lost_counts
    if key not in smooth_states:
        smooth_states[key] = None
    if key not in lost_counts:
        lost_counts[key] = 0

    if target is None:
        lost_counts[key] += 1
        lost_counts[key] = min(lost_counts[key], LOST_KEEP_FRAMES + 1)
        if smooth_states[key] is not None and lost_counts[key] <= LOST_KEEP_FRAMES:
            x, y, w, h, cx, cy, area = smooth_states[key].astype(int)
            return (x, y, w, h, area)
        smooth_states[key] = None
        return None

    # 收到新目标，重置丢失计数
    lost_counts[key] = 0
    x, y, w, h, area = target
    new_box = np.array([x, y, w, h, x + w // 2, y + h // 2, area], dtype=np.float32)
    if smooth_states[key] is None:
        smooth_states[key] = new_box
    else:
        move_distance = np.hypot(new_box[4] - smooth_states[key][4], new_box[5] - smooth_states[key][5])
        alpha = SMOOTH_ALPHA_FAST if move_distance > JUMP_THRESHOLD else SMOOTH_ALPHA_NORMAL
        smooth_states[key] = alpha * new_box + (1 - alpha) * smooth_states[key]
    x, y, w, h, cx, cy, area = smooth_states[key].astype(int)
    return (x, y, w, h, area)

def calculate_gantry(cx, frame_center_x, distance_mm):
    pixel_offset = cx - frame_center_x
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

def update_state(aim_ok, target_found):
    global current_state, state_lost_count, stable_count
    if target_found:
        state_lost_count = 0
        if aim_ok:
            if stable_count >= READY_STABLE_FRAMES:
                current_state = VisionState.READY
            else:
                current_state = VisionState.AIMING
        else:
            current_state = VisionState.AIMING
            stable_count = 0
    else:
        state_lost_count += 1
        stable_count = 0
        if state_lost_count > LOST_TO_SEARCH_FRAMES:
            current_state = VisionState.SEARCH
        else:
            current_state = VisionState.LOST

# ==========================
# 图像核心处理逻辑
# ==========================
def process_frame(frame):
    global fps, frame_count, fps_start_time, stable_count, state_lost_count
    
    height, width = frame.shape[:2]
    center_x, center_y = width // 2, height // 2

    with data_lock:
        distance_mm = last_distance_mm
        seat_dist = chassis_to_seat_dist
        grab_ext = grab_extend_dist
        claw_h = claw_to_ground_height

    # 根据前端按钮选择行为：
    # - 如果按下蓝色：识别蓝色目标，画黄色矩形并画对角线
    # - 如果按下红色：识别红色目标（兼容两个红色阈值），画黄色矩形并画对角线
    # - 如果未按：保留原始逻辑（优先绿色，其次红/蓝）
    with color_lock:
        sel_color = selected_color

    message = "SEARCHING TARGET"
    crosshair_color = (0, 0, 255)
    y_out = 0
    target_found = False
    aim_ok = False

    if sel_color == 'blue':
        # 直接找蓝色目标（以中心优先）
        lower_blue, upper_blue = COLOR_RANGES["blue"]
        best, blue_all = find_color_target(frame, lower_blue, upper_blue, TARGET_MIN_AREA, prioritize_closest=True, center_x=center_x, center_y=center_y)
        target = smooth_target(best, key='blue') if best is not None else smooth_target(None, key='blue')
        if target is not None:
            target_found = True
            x, y, w, h, area = target
            cx, cy = x + w // 2, y + h // 2
            y_out = calculate_gantry(cx, center_x, distance_mm)
            # 黄色框与对角线
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x + w, y), (x, y + h), (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            dx, dy = cx - center_x, cy - center_y
            aim_ok = abs(dx) <= AIM_TOLERANCE and abs(dy) <= AIM_TOLERANCE
            message = "BLUE SELECTED"
            crosshair_color = (0, 255, 255)
    elif sel_color == 'red':
        # 合并两个红色阈值的检测结果
        lower_red1, upper_red1 = COLOR_RANGES["red1"]
        lower_red2, upper_red2 = COLOR_RANGES["red2"]
        _, red_all1 = find_color_target(frame, lower_red1, upper_red1, TARGET_MIN_AREA, prioritize_closest=True, center_x=center_x, center_y=center_y)
        _, red_all2 = find_color_target(frame, lower_red2, upper_red2, TARGET_MIN_AREA, prioritize_closest=True, center_x=center_x, center_y=center_y)
        red_all = red_all1 + red_all2
        best = None
        if red_all:
            # 选面积最大的候选作为主目标
            best = max(red_all, key=lambda t: t[4])
        target = smooth_target(best, key='red') if best is not None else smooth_target(None, key='red')
        if target is not None:
            target_found = True
            x, y, w, h, area = target
            cx, cy = x + w // 2, y + h // 2
            y_out = calculate_gantry(cx, center_x, distance_mm)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.line(frame, (x + w, y), (x, y + h), (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            dx, dy = cx - center_x, cy - center_y
            aim_ok = abs(dx) <= AIM_TOLERANCE and abs(dy) <= AIM_TOLERANCE
            message = "RED SELECTED"
            crosshair_color = (0, 255, 255)
    else:
        # 未选择按钮：保持旧有逻辑（优先绿色）
        green_target, color_mode, red_all, blue_all = find_multi_target(frame, center_x, center_y)
        if color_mode == "GREEN" and green_target is not None:
            target = smooth_target(green_target, key='green')
            if target is not None:
                target_found = True
                x, y, w, h, area = target
                cx, cy = x + w // 2, y + h // 2
                y_out = calculate_gantry(cx, center_x, distance_mm)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
                cv2.line(frame, (center_x, center_y), (cx, cy), (255, 255, 25), 1)

                dx, dy = cx - center_x, cy - center_y
                aim_ok = abs(dx) <= AIM_TOLERANCE and abs(dy) <= AIM_TOLERANCE

                if aim_ok:
                    stable_count += 1
                    if stable_count >= READY_STABLE_FRAMES:
                        message = f"OK - GREEN | {current_state}"
                        crosshair_color = (0, 255, 0)
                    else:
                        message = f"STABILIZING | {current_state}"
                        crosshair_color = (0, 255, 255)
                else:
                    message = "ADJUSTING - GREEN"
                    crosshair_color = (0, 255, 255)
        else:
            merged_red = merge_nearby_targets(red_all, 60)
            merged_blue = merge_nearby_targets(blue_all, 60)
            for (x, y, w, h, _) in merged_red:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            for (x, y, w, h, _) in merged_blue:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            y_out = 0
            if len(merged_red) > 0 and len(merged_blue) > 0:
                message = "RED + BLUE"
            elif len(merged_red) > 0:
                message = "RED"
            elif len(merged_blue) > 0:
                message = "BLUE"
            else:
                message = f"NO TARGET | {current_state}"

    update_state(aim_ok, target_found)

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
