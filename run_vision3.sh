#!/bin/bash

# 1. 开机延迟，等待硬件就绪
sleep 10

# 2. 加载 ROS 环境
source /opt/ros/noetic/setup.bash
source /home/orangepi/catkin_ws/devel/setup.bash

export ROS_MASTER_URI=http://localhost:11311
export ROS_HOSTNAME=localhost

# 3. 启动 roscore（必须！）
echo "[$(date)] Starting roscore..." >> /home/orangepi/robot_debug.log
roscore > /home/orangepi/roscore.log 2>&1 &
sleep 3   # 等待 roscore 完全启动

# 4. 启动相机节点（使用 rosrun，私有参数加下划线）
echo "[$(date)] Starting ROS Camera Node..." >> /home/orangepi/robot_debug.log
rosrun usb_cam usb_cam_node _video_device:=/dev/video0 _pixel_format:=mjpeg _image_width:=640 _image_height:=480 _fps:=30 > /home/orangepi/usb_cam_output.log 2>&1 &

# 5. 等待相机节点初始化
sleep 8

# 6. 启动视觉/Web 脚本
echo "[$(date)] Starting Web Vision Script..." >> /home/orangepi/robot_debug.log
cd /home/orangepi/
python3 web-vision.py > /home/orangepi/web_vision_output.log 2>&1

echo "[$(date)] Startup Script Finished." >> /home/orangepi/robot_debug.log
