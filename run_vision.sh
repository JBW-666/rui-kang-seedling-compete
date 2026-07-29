#!/bin/bash

# 1. 开机后延迟 10 秒，等待香橙派的 USB 驱动、相机硬件以及系统完全就绪
sleep 10

# 2. 注入 ROS 环境变量（Systemd 后台运行必须显式加载）
source /opt/ros/noetic/setup.bash
source /home/orangepi/catkin_ws/devel/setup.bash

export ROS_MASTER_URI=http://localhost:11311
export ROS_HOSTNAME=localhost

# 3. 异步启动 ROS 相机驱动，并将日志输出到特定文件供后续排查
echo "[$(date)] Starting ROS Camera Node..." >> /home/orangepi/robot_debug.log
roslaunch ascamera hp60c.launch > /home/orangepi/ascamera_output.log 2>&1 &

# 4. 关键：等待 roscore 和相机节点完全初始化（预留 5-8 秒时间差）
sleep 8

# 5. 启动你的 Python 核心视觉/Web 脚本
echo "[$(date)] Starting Web Vision Script..." >> /home/orangepi/robot_debug.log
# 建议切换到脚本所在目录，防止 Python 内部读取相对路径文件时出错
cd /home/orangepi/
python3 web-vision.py > /home/orangepi/web_vision_output.log 2>&1

echo "[$(date)] Startup Script Finished." >> /home/orangepi/robot_debug.log
