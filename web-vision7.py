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

# 速度参数：前后/平移最大值设为 0xFA，其他命令速度按比例缩放，并保持最小 0x05
MAX_CMD_SPEED = 0xFA
MIN_CMD_SPEED = 0x05
SEARCH_MODE_SPEED = 0x0A


def scale_cmd_speed(old_value, old_max=0x07D0):
    """将原有 0..0x07D0 的速度值按比例映射到 0x05..0xFA。"""
    return int(limit(round(old_value * MAX_CMD_SPEED / old_max), MIN_CMD_SPEED, MAX_CMD_SPEED))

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
serial_lock = threading.Lock()  # 保护串口读写，避免并发

# A板数据
chassis_to_seat_dist = 300
grab_extend_dist = 0
claw_to_ground_height = 0
last_distance_mm = 300

# 状态变量
# 当前网页选择的颜色 (None, 'red', 'blue')，由前端按钮控制
selected_color = None
color_lock = threading.Lock()

# 定位(自动调整)相关状态
positioning_mode = False          # 定位按钮状态（默认关闭）
positioning_lock = threading.Lock()
position_initial_distance_error = None
position_initial_offset_error = None
position_target_last_seen = False
position_send_frame_counter = 0   # 用于每4帧发送一次命令
search_toggle = False             # 目标丢失时用于左右切换搜索方向

# 用于保护命令发送与状态变量的锁
command_lock = threading.Lock()
# 当前下行命令与速度，用于在视频左上角显示
current_cmd_lock = threading.Lock()
current_command = "Stop"
current_speed = 0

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

# 串口发送封装，线程安全：仅保留 Stop(0x00), Forward(0x01), Right(0x04)
# 反向与左平移通过给对应正向命令传入负速度表示：Forward=-speed 表示后退，Right=-speed 表示左移
# speed 为有符号 int16，范围 [-32768, 32767]
def get_frame_header():
    with positioning_lock:
        return 0xBB if positioning_mode else 0xAA


def send_cmd_serial(cmd_code, speed):
    global current_command, current_speed
    cmd_code = int(cmd_code) & 0xFF
    speed_signed = int(speed)

    if cmd_code == 0x02:
        cmd_code = 0x01
        speed_signed = -abs(speed_signed)
    elif cmd_code == 0x03:
        cmd_code = 0x04
        speed_signed = -abs(speed_signed)

    if cmd_code not in (0x00, 0x01, 0x04):
        cmd_code = 0x00
        speed_signed = 0

    speed_clamped = int(limit(speed_signed, -32768, 32767))

    def update_display_state():
        global current_command, current_speed
        current_speed = speed_clamped
        if cmd_code == 0x00:
            current_command = "Stop"
        elif cmd_code == 0x01:
            current_command = "Backward" if speed_clamped < 0 else "Forward"
        elif cmd_code == 0x04:
            current_command = "Left" if speed_clamped < 0 else "Right"
        else:
            current_command = f"Cmd{cmd_code}"

    if a_board is None or not a_board.is_open:
        with current_cmd_lock:
            update_display_state()
        return False

    try:
        frame_header = get_frame_header()
        frame = struct.pack('>B B h 2B', frame_header, cmd_code & 0xFF, speed_clamped, 0x0D, 0x0A)
        with serial_lock:
            a_board.write(frame)
            a_board.flush()
        with current_cmd_lock:
            update_display_state()
        return True
    except Exception:
        try:
            with serial_lock:
                a_board.reset_output_buffer()
        except Exception:
            pass
        return False

# 停止运动命令
def send_stop():
    # 使用 cmd_code=0x00, speed=0
    send_cmd_serial(0x00, 0)

def read_a_board():
    global chassis_to_seat_dist, grab_extend_dist, claw_to_ground_height, last_distance_mm
    if a_board is None or not a_board.is_open:
        return
    try:
        # 保护串口读写
        with serial_lock:
            # 上行协议（与 上行数据.py 统一）:
            # 帧格式: 0xAA + dist(2) + extend(2) + height(2) + 0x0D 0x0A
            # 总长度: 1 + 6 + 2 = 9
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
        # 更新共享数据（距离/伸出/爪高）
        with data_lock:
            if 0 <= dist <= 5000:
                chassis_to_seat_dist = dist
                last_distance_mm = dist
            if 0 <= extend <= 5000:
                grab_extend_dist = extend
            if 0 <= height <= 5000:
                claw_to_ground_height = height
    except Exception:
        try:
            with serial_lock:
                a_board.reset_input_buffer()
        except Exception:
            pass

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
    global fps, frame_count, fps_start_time
    global position_initial_distance_error, position_initial_offset_error
    global positioning_mode, position_send_frame_counter, search_toggle  # ✅ 修正3：补全global声明
    """处理图像并在定位模式下下发移动/平移命令。
    - 定位按钮默认关闭（Manual）；按下切换到定位（positioning_mode），此后由此逻辑发送命令
    - 保护所有共享变量与串口写操作的锁
    - 每4帧发送一次命令
    - 目标丢失时进入搜索（左右小幅平移切换）
    """
    # 畸变校正
    frame = cv2.undistort(frame, CAMERA_MATRIX, DISTORTION_COEFFICIENTS, None, CAMERA_MATRIX)
    height, width = frame.shape[:2]
    center_x, center_y = int(CX), int(CY)

    with data_lock:
        distance_mm = last_distance_mm
        seat_dist = chassis_to_seat_dist
        extend_dist = grab_extend_dist          # 新增
        height_val = claw_to_ground_height      # 新增

    with color_lock:
        sel_color = selected_color

    # 检测目标
    y_out = None
    target_found = False
    ellipses = []
    if sel_color == 'blue':
        lower_blue, upper_blue = COLOR_RANGES['blue']
        ellipses = find_elliptical_targets(frame, lower_blue, upper_blue)
    elif sel_color == 'red':
        lower_red1, upper_red1 = COLOR_RANGES['red1']
        lower_red2, upper_red2 = COLOR_RANGES['red2']
        ellipses = find_elliptical_targets(frame, lower_red1, upper_red1) + find_elliptical_targets(frame, lower_red2, upper_red2)

    # 绘制目标框与首目标物理坐标
    for idx, (center, axes, angle, (x, y, w, h)) in enumerate(ellipses):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.line(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.line(frame, (x + w, y), (x, y + h), (0, 255, 255), 2)
        cv2.circle(frame, center, 4, (0, 255, 255), -1)
        if idx == 0:
            cx, cy = center
            y_out = calculate_gantry(cx, distance_mm)
            target_found = True
            break

    # 基础叠加信息
    crosshair_color = (0, 0, 255)
    # 若不在定位模式，则始终显示 Manual（即手动），以符合需求
    with positioning_lock:
        pmode = positioning_mode

    # ---------- 左下角信息显示 ----------
    h = frame.shape[0]
    base_y = h - 30          # 从底部向上 30 像素开始
    cv2.putText(frame, f"Dist: {seat_dist}mm", (10, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    if y_out is not None:
        cv2.putText(frame, f"Y: {y_out} mm", (10, base_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    else:
        cv2.putText(frame, f"Y: -- mm", (10, base_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv2.putText(frame, f"Extend: {extend_dist}mm", (10, base_y - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
    cv2.putText(frame, f"Height: {height_val}mm", (10, base_y - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    # 在左上角显示下行命令和速度（实时）
    with current_cmd_lock:
        cmd_disp = current_command
        spd_disp = current_speed
    cv2.putText(frame, f"Cmd: {cmd_disp} {spd_disp}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # 定位控制逻辑
    with positioning_lock:
        pmode = positioning_mode

    action_text = None
    # 每帧自增计数，用于节流发送命令（每4帧一次）
    position_send_frame_counter = (position_send_frame_counter + 1) % 4

    if pmode:
        # 进入定位模式：锁定颜色按钮（前端会根据 /get_position 返回值禁止修改颜色）
        # 若未检测到目标，则进行搜索策略（左右交替小幅平移）
        if not target_found:
            # 目标丢失：继续寻找
            action_text = "Adjusting..."
            # 仅每4帧发送一次搜索命令
            if position_send_frame_counter == 0:
                # 切换搜索方向并发送小幅平移（固定搜索速度，最小档）
                search_toggle = not search_toggle
                strafe_speed = SEARCH_MODE_SPEED
                if search_toggle:
                    # 向左平移：Right 负值表示左移
                    with command_lock:
                        send_cmd_serial(0x04, -strafe_speed)
                else:
                    # 向右平移
                    with command_lock:
                        send_cmd_serial(0x04, strafe_speed)
            # 在画面显示调整中与进度（搜索时显示 0%）
            cv2.putText(frame, "Adjusting... 0%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
            position_target_last_seen = False
        else:
            # 找到目标，执行闭环调整
            position_target_last_seen = True
            # 计算偏差
            dist_err = distance_mm - BEST_GRAB_DISTANCE_MM  # 正为距离大于目标(太远)
            dist_err_abs = abs(dist_err)
            offset_err = y_out if y_out is not None else 0
            offset_err_abs = abs(offset_err)

            # 初始化初始误差（仅在首次检测到时设置）
            if position_initial_distance_error is None:
                position_initial_distance_error = max(dist_err_abs, 1)
            if position_initial_offset_error is None:
                position_initial_offset_error = max(offset_err_abs, 1)

            # 防止除零
            denom_dist = max(position_initial_distance_error, 1)
            denom_offset = max(position_initial_offset_error, 1)

            # 计算加权平均当前误差比率（使用等权重）
            ratio_dist = dist_err_abs / denom_dist
            ratio_offset = offset_err_abs / denom_offset
            weighted_ratio = 0.5 * ratio_dist + 0.5 * ratio_offset
            # 为用户更直观显示进度，转换为 "已完成百分比"
            progress_pct = int(max(0.0, min(1.0, 1.0 - weighted_ratio)) * 100)

            cv2.putText(frame, f"Adjusting... {progress_pct}%", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

            # 判断是否已经在容差带内：距离 100..140, 横向 -30..30
            distance_ok = (100 <= distance_mm <= 140)
            lateral_ok = (-30 <= offset_err <= 30)

            # 每4帧发送一次命令
            if position_send_frame_counter == 0:
                # 优先处理距离：如果距离不在容差内则做前进/后退
                if not distance_ok:
                    if distance_mm > 150:
                        # 太远 -> 前进
                        # 根据距离偏差选择速度（按 0xFA 最大值等比例缩放）
                        d = dist_err_abs
                        if d > 80:
                            spd = MAX_CMD_SPEED
                        elif d >= 40:
                            low, high = scale_cmd_speed(0x04B0), MAX_CMD_SPEED
                            spd = int(low + (high - low) * (d - 40) / (80 - 40))
                        else:
                            low, high = scale_cmd_speed(0x01F4), scale_cmd_speed(0x04B0)
                            spd = int(low + (high - low) * d / 40)
                        spd = limit(spd, MIN_CMD_SPEED, MAX_CMD_SPEED)
                        with command_lock:
                            send_cmd_serial(0x01, spd)
                    elif distance_mm < 90:
                        # 太近 -> 后退：Forward 负值表示后退
                        d = dist_err_abs
                        if d > 80:
                            spd = MAX_CMD_SPEED
                        elif d >= 40:
                            low, high = scale_cmd_speed(0x04B0), MAX_CMD_SPEED
                            spd = int(low + (high - low) * (d - 40) / (80 - 40))
                        else:
                            low, high = scale_cmd_speed(0x01F4), scale_cmd_speed(0x04B0)
                            spd = int(low + (high - low) * d / 40)
                        spd = limit(spd, MIN_CMD_SPEED, MAX_CMD_SPEED)
                        with command_lock:
                            send_cmd_serial(0x01, -spd)
                    else:
                        # 在 90..150 且不在 100..140 时采取小速微调
                        d = dist_err_abs
                        if d > 80:
                            spd = MAX_CMD_SPEED
                        elif d >= 40:
                            low, high = scale_cmd_speed(0x04B0), MAX_CMD_SPEED
                            spd = int(low + (high - low) * (d - 40) / (80 - 40))
                        else:
                            low, high = scale_cmd_speed(0x01F4), scale_cmd_speed(0x04B0)
                            spd = int(low + (high - low) * d / 40)
                        spd = limit(spd, MIN_CMD_SPEED, MAX_CMD_SPEED)
                        # 根据 dist_err 正负选择前/后
                        if dist_err > 0:
                            with command_lock:
                                send_cmd_serial(0x01, spd)
                        else:
                            with command_lock:
                                send_cmd_serial(0x01, -spd)

                # 当距离接近可进行左右对中时，处理左右平移
                if distance_ok and not lateral_ok:
                    # 根据 offset_err 方向发送平移命令（目标偏右 -> 向左平移）
                    d = offset_err_abs
                    if d > 60:
                        spd = MAX_CMD_SPEED
                    elif d >= 30:
                        low, high = scale_cmd_speed(0x03E8), MAX_CMD_SPEED
                        spd = int(low + (high - low) * (d - 30) / (60 - 30))
                    else:
                        low, high = scale_cmd_speed(0x0190), scale_cmd_speed(0x03E8)
                        spd = int(low + (high - low) * d / 30)
                    spd = limit(spd, MIN_CMD_SPEED, MAX_CMD_SPEED)
                    if offset_err > 30:
                        # 偏右 -> 向左平移：Right 负值表示左移
                        with command_lock:
                            send_cmd_serial(0x04, -spd)
                    elif offset_err < -30:
                        # 偏左 -> 向右平移
                        with command_lock:
                            send_cmd_serial(0x04, spd)

                # 如果距离和左右都达标，则停止并完成
                if distance_ok and lateral_ok:
                    # 发送停止命令
                    with command_lock:
                        send_stop()
                    # 标记结束：显示 OK 并自动退出定位模式，解锁颜色按钮
                    cv2.putText(frame, "OK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 3)
                    # 通过锁修改定位状态与初始误差
                    with positioning_lock:
                        positioning_mode = False
                    # 重置初始误差
                    position_initial_distance_error = None
                    position_initial_offset_error = None
                    # 前端会在 /get_position 中看到已关闭并解锁
                    action_text = "OK"
            # end send_frame_counter
    else:
        # 未处于定位 -> 手动模式：仍然每4帧发送一次命令，使用 0xAA 帧头
        action_text = "Manual"
        if position_send_frame_counter == 0:
            with command_lock:
                send_stop()

    # FPS 显示
    frame_count += 1
    if time.time() - fps_start_time >= 1.0:
        fps = frame_count / (time.time() - fps_start_time)
        frame_count = 0
        fps_start_time = time.time()
    cv2.putText(frame, f"FPS: {fps:.1f}", (480, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    # 如果 action_text 在上面未绘制 OK，绘制当前模式信息
    if action_text and action_text != "OK":
        # 在左上角绘制当前模式（Manual 或 Adjusting...）
        cv2.putText(frame, action_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

    return frame

# ==========================
# ROS图像回调
# ==========================
def image_callback(msg):
    global output_frame  # ✅ 修正4：添加global声明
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
            <button id="btn_pos" class="btn" style="background:#33cc66" onclick="togglePos()">定位</button>
          </div>
        </div>

        <script>
          async function setColor(c){
            const res = await fetch('/set_color?color=' + encodeURIComponent(c));
            return res.json();
          }
          async function togglePos(){
            try{
              const res = await fetch('/toggle_position');
              const j = await res.json();
              updateButtons(j.selected || null, j.positioning || false);
            }catch(e){ console.error(e) }
          }
          async function getPosition(){
            try{
              const r = await fetch('/get_position');
              return await r.json();
            }catch(e){ return {positioning:false}; }
          }
          async function getColor(){
            try{
              const r = await fetch('/get_color');
              return await r.json();
            }catch(e){ return {selected:null}; }
          }
          function updateButtons(sel, positioning){
            const red = document.getElementById('btn_red');
            const blue = document.getElementById('btn_blue');
            const pos = document.getElementById('btn_pos');
            // 恢复默认亮度
            red.style.filter = 'brightness(100%)';
            blue.style.filter = 'brightness(100%)';
            // 根据选色高亮
            if(sel === 'red'){
              red.style.filter = 'brightness(60%)';
            } else if(sel === 'blue'){
              blue.style.filter = 'brightness(60%)';
            }
            // 若处于定位模式，锁定颜色按钮
            if(positioning){
              red.disabled = true; blue.disabled = true;
              red.style.opacity = 0.5; blue.style.opacity = 0.5;
              pos.style.background = '#ff3333';
              pos.textContent = '定位(进行中)';
            } else {
              red.disabled = false; blue.disabled = false;
              red.style.opacity = 1.0; blue.style.opacity = 1.0;
              pos.style.background = '#33cc66';
              pos.textContent = '定位';
            }
          }
          async function toggle(c){
            try{
              const data = await setColor(c);
              // data may include {selected, locked}
              const pos = await getPosition();
              updateButtons(data.selected || null, pos.positioning || false);
              if(data.locked){ alert('当前处于定位模式，颜色不可更改'); }
            }catch(e){ console.error(e) }
          }
          // 页面加载时查询当前选择和定位状态
          (async function(){
            try{
              const j = await getColor();
              const p = await getPosition();
              updateButtons(j.selected || null, p.positioning || false);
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
    # 如果正在定位，禁止颜色切换
    with positioning_lock:
        locked = positioning_mode
    if locked:
        with color_lock:
            return jsonify({'selected': selected_color, 'locked': True})

    with color_lock:
        if color in ('red', 'blue'):
            # 再次按下同色则取消选择
            if selected_color == color:
                selected_color = None
            else:
                selected_color = color
        else:
            selected_color = None
        return jsonify({'selected': selected_color, 'locked': False})


@app.route('/get_color')
def get_color_route():
    with color_lock, positioning_lock:
        return jsonify({'selected': selected_color, 'locked': positioning_mode})


@app.route('/get_position')
def get_position_route():
    with positioning_lock:
        return jsonify({'positioning': positioning_mode})


@app.route('/toggle_position')
def toggle_position_route():
    global positioning_mode, position_initial_distance_error, position_initial_offset_error
    with positioning_lock:
        positioning_mode = not positioning_mode
        # 进入定位则初始化初始误差为 None，让第一次检测到目标时设定
        if positioning_mode:
            position_initial_distance_error = None
            position_initial_offset_error = None
        else:
            # 退出定位时停止小车
            with command_lock:
                try:
                    send_stop()
                except Exception:
                    pass
        return jsonify({'positioning': positioning_mode})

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
